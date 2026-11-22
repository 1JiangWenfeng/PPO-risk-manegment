"""Bounded independent readers: full axes, one cross-section at a time.

Only storage readers and independently written validation live here. This module
does not import producer market, signal, execution, or allocation code.
"""
from pathlib import Path
from collections.abc import Mapping, Sequence
import json
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

from .audit_inputs import require, close, read_json, REPO
from .contracts import validate_config


def rectangular_days(path, codes, expected_dates=None, columns=None):
    """Validate every date/code key across arbitrary parquet batch boundaries."""
    n=len(codes); require(n>0,'empty rectangular code axis')
    source=pq.ParquetFile(path)
    require(source.metadata.num_rows % n == 0,'incomplete rectangular evidence')
    parts=[]; count=0; seen=0; previous=None
    for batch in source.iter_batches(batch_size=32768, columns=columns, use_threads=False):
        offset=0
        while offset<len(batch):
            take=min(n-count,len(batch)-offset)
            parts.append(batch.slice(offset,take)); count+=take; offset+=take
            if count!=n: continue
            frame=pa.Table.from_batches(parts).to_pandas()
            day=int(frame.date.iloc[0])
            require((frame.date==day).all() and frame.code.tolist()==list(codes), 'rectangular date/code axes or ordering')
            require(previous is None or day>previous,'duplicate/unsorted evidence dates')
            if expected_dates is not None:
                require(seen<len(expected_dates) and day==int(expected_dates[seen]),'evidence calendar differs')
            yield day,frame
            previous=day; seen+=1; parts=[]; count=0
    require(not parts,'partial final evidence row')
    if expected_dates is not None: require(seen==len(expected_dates),'missing evidence dates')


class DailyFlags:
    def __init__(self, dates, codes, buy, sell):
        self.days={int(d):i for i,d in enumerate(dates)}
        self.codes=list(codes); self.cols={c:i for i,c in enumerate(codes)}
        self.buy,self.sell=buy,sell
        self.loc=self

    def __getitem__(self,key):
        if isinstance(key,tuple):
            (day,code),field=key
            require(field in ('can_buy','can_sell'),'unknown quote flag')
            return (self.buy if field=='can_buy' else self.sell)[self.days[int(day)],self.cols[code]]
        i=self.days[int(key)]
        return pd.DataFrame({'can_buy':self.buy[i], 'can_sell':self.sell[i]},index=self.codes)


class DailyScores:
    def __init__(self,dates,codes,weights):
        self.days={int(d):i for i,d in enumerate(dates)};self.codes=codes;self.weights=weights;self.loc=self

    def __getitem__(self,day):
        return pd.DataFrame({'q5_weight':self.weights[self.days[int(day)]]},index=self.codes)


class JsonRecords(Sequence):
    """Offsets only; each record is parsed on demand, never the whole journal."""
    def __init__(self,path):
        self.path=Path(path);self.offsets=[]
        with self.path.open('rb') as stream:
            while True:
                offset=stream.tell();line=stream.readline()
                if not line:break
                if line.strip():self.offsets.append(offset)

    def __len__(self):return len(self.offsets)

    def __getitem__(self,i):
        if isinstance(i,slice):return [self[j] for j in range(*i.indices(len(self)))]
        with self.path.open('rb') as stream:
            stream.seek(self.offsets[i]);return json.loads(stream.readline())


class JsonByKey(Mapping):
    def __init__(self,records,key):
        self.records=records;self.index={}
        for i,item in enumerate(records):
            value=item[key]; require(value not in self.index,'duplicate journal '+key)
            self.index[value]=i

    def __iter__(self):return iter(self.index)
    def __len__(self):return len(self.index)
    def __getitem__(self,key):return self.records[self.index[key]]


class RebuiltHoldings(Mapping):
    """Independent reconstruction scratch, external to sealed evidence.

    Lifetime owns a temporary directory; no cached evidence is trusted across
    audits. Entries are written only by the independent account reconstruction.
    """
    def __init__(self, directory=None):
        self.temp=tempfile.TemporaryDirectory(prefix='q5-independent-holdings-',dir=directory)
        self.days={}

    def __setitem__(self,day,value):
        path=Path(self.temp.name)/(str(day)+'.json')
        path.write_text(json.dumps(value,allow_nan=False,separators=(',',':')),encoding='utf-8')
        self.days[day]=path

    def __getitem__(self,day):return read_json(self.days[day])
    def __iter__(self):return iter(self.days)
    def __len__(self):return len(self.days)


class AccountDayCursor:
    """Strictly ordered account rows; at most one day plus one input batch."""
    def __init__(self,path,schema,allowed_dates):
        self.path=Path(path);self.schema=schema;self.allowed=set(map(int,allowed_dates))
        self.iterator=self._days();self.current=next(self.iterator,None);self.last=None

    def _days(self):
        if self.path.suffix=='.parquet':
            source=pq.ParquetFile(self.path)
            require(source.schema_arrow.names==self.schema['columns'],'account schema '+self.path.name)
            chunks=(b.to_pandas() for b in source.iter_batches(batch_size=16384,use_threads=False))
        else:chunks=pd.read_csv(self.path,float_precision='round_trip',chunksize=16384)
        pending=[];day=None;previous=None
        for chunk in chunks:
            require(list(chunk.columns)==self.schema['columns'],'account schema '+self.path.name)
            require(chunk.date.notna().all() and chunk.date.is_monotonic_increasing,
                    'unsorted account dates '+self.path.name)
            require(chunk.date.isin(self.allowed).all(), 'orphan account date '+self.path.name)
            for date,group in chunk.groupby('date',sort=False):
                date=int(date)
                require(date in self.allowed,'orphan account date '+self.path.name)
                if day is not None and date!=day:
                    result=pd.concat(pending,ignore_index=True)
                    self._validate(result)
                    yield day,result
                    previous=day;pending=[]
                require(previous is None or date>previous,'unsorted account dates '+self.path.name)
                day=date;pending.append(group)
        if pending:
            result=pd.concat(pending,ignore_index=True);self._validate(result);yield day,result

    def _validate(self,frame):
        keys=self.schema['sort_keys']
        require(not frame.duplicated(keys).any(),'duplicate '+self.path.name)
        require(frame[keys].reset_index(drop=True).equals(frame.sort_values(keys)[keys].reset_index(drop=True)),'unsorted '+self.path.name)

    def at(self,day):
        require(self.last is None or day>self.last,'account cursor must advance')
        self.last=day
        if self.current is None or self.current[0]>day:return pd.DataFrame(columns=self.schema['columns'])
        require(self.current[0]==day,'unconsumed account date')
        result=self.current[1];self.current=next(self.iterator,None);return result

    def finish(self):require(self.current is None,'unconsumed account tail')


def read_inputs_stream(folder,cfg):
    folder=Path(folder);schema=read_json(folder/'schema.json')
    require(schema['schema_version']==1,'input schema version')
    kind=schema['evidence_kind'];require(kind in ('synthetic_engineering','bound_research'),'input evidence kind')
    approved=read_json(REPO/'configs/q5-stock-bond-gold.json')
    validate_config(cfg if kind=='bound_research' else {**cfg,'sources':approved['sources']})
    dates=np.asarray(schema['dates'],dtype=np.int64);codes=schema['codes'];stock=schema['stock_codes']
    require(len(dates)>252 and np.all(np.diff(dates)>0),'input date axis')
    require(codes==sorted(set(codes)) and stock==sorted(set(stock)),'input code order')
    if kind=='bound_research':
        require(int(cfg['start'].replace('-','')) in dates and dates[-1]==int(cfg['end'].replace('-','')),'bound research must cover full frozen evaluation calendar')
    ev=read_json(folder/'calendar_audit.json')
    require(ev['matched'] is True and ev['deleted_observations']==0 and ev['stock_observations']==len(dates) and ev['stock_history_start']==int(dates[0]) and ev['end']==int(dates[-1]),'calendar source evidence')
    for name in ('prices.parquet','quote_status.parquet','scores.parquet','states.parquet','calendar.csv','market_features.csv'):
        require(schema['sort_keys'][name]==(['date','code'] if name in ('prices.parquet','quote_status.parquet','scores.parquet') else ['date']),'declared evidence sort keys')
    classes={c:'calibration' if c=='510300.SH' else 'gold' if c=='518880.SH' else 'treasury' if c in ('511010.SH','CBA00621') else 'stock' for c in codes}
    require(stock==[c for c in codes if classes[c]=='stock'],'original stock axis')
    cols=np.array([codes.index(c) for c in stock]);shape=(len(dates),len(codes))
    prices=np.empty(shape);buy=np.empty(shape,bool);sell=np.empty(shape,bool)
    eligible=np.empty((len(dates),len(stock)),bool)
    digests={v['sha256'] for v in cfg['sources'].values()}
    previous_raw=np.full(len(stock),np.nan)
    price_iter=rectangular_days(folder/'prices.parquet',codes,dates)
    quote_iter=rectangular_days(folder/'quote_status.parquet',codes,dates)
    # zip(strict=True) forces validation of the trailing row of both generators.
    for i,((day,p),(qday,q)) in enumerate(zip(price_iter,quote_iter,strict=True)):
        require(day==qday,'quote/price day mismatch')
        a=p.research_price.to_numpy(float)
        require(not np.isinf(a).any() and np.all(a[np.isfinite(a)]>0),'invalid research prices')
        require(p['class'].tolist()==list(classes.values()),'asset class changes')
        require(p.price_basis.notna().all() and (p.price_basis.str.len()>0).all(),'price basis absent')
        require(set(p.source_sha256)<=digests,'unbound price source')
        limit=pd.to_datetime(str(day)+' '+cfg['available_time'],utc=True)
        require((pd.to_datetime(p.available_at,utc=True)<=limit).all(),'price available after signal assumption')
        require(not q.verified.any(),'uncertified quotes must remain explicit')
        for k in ('can_buy','can_sell'):require(pd.api.types.is_bool_dtype(q[k]),'quote flags must be boolean')
        s=q.iloc[cols];raw=s.close.to_numpy(float)
        close(a[cols],np.where(np.isfinite(raw)&(raw>0),raw,np.nan),'raw research close',nan=True)
        valid=np.ones(len(stock),bool)
        for field in ('open','high','low','close','volume','amt'):
            v=s[field].to_numpy(float);valid &= np.isfinite(v)&(v>0)
        eligible[i]=valid
        low=s.low.to_numpy(float);high=s.high.to_numpy(float);change=s.pct_chg.to_numpy(float)
        valid &= (raw>=low*(1-1e-4))&(raw<=high*(1+1e-4))&(low<=high)
        direction=np.where(np.isfinite(change),change,raw-previous_raw)
        one=np.isclose(low,high,rtol=1e-8,atol=1e-8)
        up=one&((direction>0)|~np.isfinite(direction));down=one&((direction<0)|~np.isfinite(direction))
        close(s.direction,direction,'quote price direction',nan=True)
        close(s.reason_bits,(~valid).astype(int)+2*up+4*down,'quote restriction bits',atol=0)
        eb=np.zeros(len(codes),bool);es=eb.copy();eb[cols]=valid&~up;es[cols]=valid&~down
        for j,c in enumerate(codes):
            if classes[c]=='stock':continue
            if c=='CBA00621':eb[j]=es[j]=np.isfinite(a[j]) and a[j]>0
            else:
                r=q.iloc[j];eb[j]=es[j]=(False if pd.isna(r.tradable) else bool(r.tradable)) and np.isfinite(r.volume_lots) and r.volume_lots>0 and np.isfinite(r.amount_cny) and r.amount_cny>0 and np.isfinite(a[j])
        require(np.array_equal(q.can_buy,eb) and np.array_equal(q.can_sell,es),'independent quote flags')
        prices[i]=a;buy[i]=eb;sell[i]=es;previous_raw=raw.copy()
    first=max(0,int(np.searchsorted(dates,20170101))-20);eligible[:first]=False
    tables={}
    for name in ('states.parquet','calendar.csv','market_features.csv'):
        f=pd.read_parquet(folder/name) if name.endswith('parquet') else pd.read_csv(folder/name,float_precision='round_trip')
        require(not f.date.duplicated().any() and f.date.tolist()==sorted(f.date.tolist()),name+' duplicate/unsorted date')
        tables[name]=f
    cal=tables['calendar.csv'];close(cal.date,dates,'calendar axes')
    w=pd.to_datetime(dates.astype(str)).isocalendar();ids=list(zip(w.year,w.week))
    weekly=np.array([i==len(dates)-1 or ids[i]!=ids[i+1] for i in range(len(dates))])
    require(np.array_equal(cal.is_weekly_signal.to_numpy(),weekly),'weekly schedule')
    close(cal.execution_date,np.r_[dates[1:],np.nan],'next observed execution date',nan=True)
    require((cal.information_time==cfg['available_time']).all(),'information time')
    risk=np.zeros(shape,bool);run=np.zeros(len(codes),np.int64)
    for i,row in enumerate(prices):
        run=np.where(np.isfinite(row)&(row>0),run+1,0);risk[i]=run>=253
    return dict(root=folder.parent,folder=folder,schema=schema,dates=dates,codes=codes,prices=prices,classes=classes,
                quotes=DailyFlags(dates,codes,buy,sell),risk_eligible=risk,original_eligible=eligible,
                weekly=set(map(int,dates[weekly])),tables=tables,streaming=True)


def verify_scores_stream(data,cfg):
    stock=data['schema']['stock_codes'];n=len(stock);dates=data['dates'];codes=data['codes']
    path=data['folder']/'scores.parquet';count=pq.ParquetFile(path).metadata.num_rows//n
    q_all=np.empty((count,n));ds=[];state=np.full(n,np.nan);prior=np.zeros(n,bool);started=False;last=None
    order=data['schema']['model_order'];weights={'LightGBM':.375,'XGBoost':.375,'MLP':.25}
    require(set(order)==set(weights) and len(order)==3,'model order')
    cols=[codes.index(c) for c in stock];etfs=[codes.index(c) for c in ('511010.SH','518880.SH')]
    for i,(day,f) in enumerate(rectangular_days(path,stock)):
        row=int(np.searchsorted(dates,day));require(row<len(dates) and dates[row]==day,'score dates absent from market')
        close(f.observation_row,np.full(n,row),'score absolute row binding')
        eligible=f.original_eligible.to_numpy();require(eligible.dtype==bool,'original score eligibility')
        require(np.array_equal(eligible,data['original_eligible'][row]),'independent original eligibility')
        raw=np.zeros(n)
        for name in order:
            p=f[name].to_numpy(np.float64)
            require(np.array_equal(p.astype(np.float32).astype(float),p,equal_nan=True),'predictions not original float32')
            require(np.array_equal(np.isfinite(p),eligible),'original score mask '+name)
            raw+=weights[name]*p
        close(f.raw_score,raw,'model blend',nan=True)
        risk=data['risk_eligible'][row,cols];current=data['prices'][row,cols]
        require(np.array_equal(f.risk_eligible,risk),'risk history mask')
        reasons=np.where(~np.isfinite(current),'missing_current_price',np.where(risk,'complete_history','incomplete_contiguous_history'))
        require(np.array_equal(f.exclusion_reason,reasons),'risk exclusion reasons')
        ready=risk.any() and data['risk_eligible'][row,etfs].all()
        require(np.array_equal(f.warmup_only,np.full(n,not ready)),'membership warmup')
        if last is None or row!=last+1:state[:]=np.nan;prior[:]=False
        state=np.where(np.isfinite(state),raw*.125+state*.875,raw)
        close(f.ema_score,state,'EMA '+str(day),nan=True)
        rank=np.full(n,np.nan);q=np.zeros(n)
        if ready:
            started=True;valid=risk&np.isfinite(state);values=state[valid];size=len(values);require(size>0,'empty ready pool')
            base=rankdata(values,method='average')/size
            band=rankdata(-values,method='min')-1<size/5*cfg['membership_buffer']
            scores=rankdata(base+(prior[valid]&band),method='average')/size;rank[valid]=scores
            lower=rankdata(scores,method='min')-1;upper=rankdata(scores,method='max')
            q[valid]=np.maximum(0.,upper-np.maximum(lower,.8*size))/(upper-lower)/(.2*size);prior=q>0
        else:require(not started,'readiness disappeared after first basket')
        close(f['rank'],rank,'buffered ranks '+str(day),nan=True)
        persisted=f.q5_weight.to_numpy(float)
        require(np.isfinite(persisted).all() and (persisted>=0).all(),'Q5 weight domain '+str(day))
        require(np.array_equal(persisted>0,q>0),'Q5 member identity '+str(day))
        close(persisted,q,'Q5 membership '+str(day))
        # Independently validate the mathematics above, then retain the exact
        # persisted values used by production snapshots and targets. Equivalent
        # rank-overlap arithmetic can round differently at a fractional edge.
        ds.append(day);q_all[i]=persisted;last=row
    require(len(ds)>0,'empty score evidence')
    return DailyScores(ds,stock,q_all)
