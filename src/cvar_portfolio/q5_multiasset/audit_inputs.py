"""Read-only, independent persisted input audit and shared evidence readers.

No producer imports. A pending manifest is an explicit pre-audit snapshot;
a sealed manifest covers every file except itself, including audit outputs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .contracts import validate_config

PROBS = ['p_low', 'p_normal', 'p_stress']
FEATURES = ['volatility_20', 'drawdown_60', 'down_breadth_5']
ARMS = ('T','G','S','B0','B1','R0','R1','R2')
REPO = Path(__file__).resolve().parents[3]
# T10 extends this code-owned list with its CLI entrypoints and directly reused
# runtime helpers. Evidence/config cannot shrink the required code inventory.
REQUIRED_RUNTIME_FILES = ('scripts/run_q5_multiasset.py', 'scripts/audit_q5_multiasset.py',
    'scripts/report_q5_multiasset.py', 'src/cvar_portfolio/__init__.py',
    'src/cvar_portfolio/config.py', 'src/cvar_portfolio/contracts.py', 'src/cvar_portfolio/paths.py',
    'src/cvar_portfolio/etf/__init__.py', 'src/cvar_portfolio/etf/artifacts.py',
    'src/cvar_portfolio/etf/contracts.py')
PENDING = {'audits/inputs.json','metrics.json','annual_metrics.csv','comparisons.json','report.md','status.json',
           *('audits/'+kind+'/'+arm+'.json' for kind in ('accounts','risk') for arm in ARMS),
           *('figures/'+name+'.png' for name in ('nav','drawdown','weights','risk','corrections_costs'))}


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def close(actual, expected, label, atol=1e-10, rtol=0., nan=False):
    a,b=np.asarray(actual,dtype=float),np.asarray(expected,dtype=float)
    require(a.shape==b.shape and np.allclose(a,b,atol=atol,rtol=rtol,equal_nan=nan), label)


def read_json(path):
    def invalid(value):
        raise EvidenceError('nonfinite JSON constant: '+value)
    return json.loads(Path(path).read_text(encoding='utf-8'),parse_constant=invalid)


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def contained(root, name):
    require(isinstance(name,str) and bool(name) and not Path(name).is_absolute(),'relative evidence path required')
    path=(Path(root)/name).resolve()
    require(path.is_relative_to(Path(root).resolve()),'evidence path escapes root')
    return path


def manifest(root):
    root=Path(root)
    m=read_json(root/'manifest.json')
    require(m.get('schema_version')==1 and m.get('scope') in ('audit_pending','sealed'),'manifest schema/scope')
    files=m['files']; excluded=m.get('pending_outputs',[])
    require(isinstance(files,dict) and bool(files),'empty output manifest')
    require(len(excluded)==len(set(excluded)) and set(excluded)<=PENDING,'unsupported pending exclusions')
    require(m['scope']=='audit_pending' or not excluded,'sealed manifest cannot exclude audit outputs')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}-{'manifest.json'}
    require(set(files)==actual-set(excluded),'manifest coverage differs from disk')
    for name,digest in files.items():
        require(sha(contained(root,name))==digest,'output SHA mismatch: '+name)
    return m


def evidence_kind(folder):
    try:
        return read_json(Path(folder)/'schema.json').get('evidence_kind','unknown')
    except (ValueError,OSError):
        return 'unknown'


def checked_call(kind, operation, evidence='unknown'):
    try:
        detail=operation()
        return dict(schema_version=1,audit=kind,evidence_kind=evidence,passed=True,engineering_integrity=True,**(detail or {}))
    except (ValueError,KeyError,TypeError,IndexError,OSError,AssertionError,ArithmeticError) as error:
        return dict(schema_version=1,audit=kind,evidence_kind=evidence,passed=False,engineering_integrity=False,
                    errors=[type(error).__name__+': '+str(error)])


def _bound_inventory(bound,cfg):
    """Anchor a research bundle to the approved manifest, not its own claims."""
    registration=cfg['sources']['q5_manifest']
    path=Path(registration['path'])
    frozen=path.resolve() if path.is_absolute() else contained(REPO,registration['path'])
    require(sha(frozen)==registration['sha256'],'frozen Q5 manifest identity')
    expected=read_json(frozen)
    require(isinstance(expected,dict) and bool(expected),'frozen Q5 manifest entries')
    bundle=frozen.parent.parent
    require(Path(bound['bundle']['path']).resolve()==bundle,'bundle must use registered manifest parent')
    require(bound['bundle']['files']==expected,'complete frozen bundle inventory/digests')
    for relative in expected:
        contained(bundle,relative)
    for directory,suffixes in (('q5risk',{'.py','.pyd','.so'}),('models',{'.txt','.pt','.ubj'})):
        for file in (bundle/directory).rglob('*'):
            if file.is_file() and file.suffix.lower() in suffixes:
                require(file.relative_to(bundle).as_posix() in expected,'unlisted bundle source/model')
    _code_inventory(bound)


def _code_inventory(bound):
    """Synthetic source substitutions never waive current project identities."""
    package=REPO/'src/cvar_portfolio/q5_multiasset'
    required={p.relative_to(REPO).as_posix() for p in package.rglob('*.py')}
    require(bool(required),'current Q5 multiasset package missing')
    required.update(REQUIRED_RUNTIME_FILES)
    files=bound['code']['files']
    require(required<=set(files),'complete current Q5 multiasset code inventory')
    for name in files:
        require(not Path(name).is_absolute() and Path(name).as_posix()==name,'code identity must be repository-relative POSIX')
        contained(REPO,name)


def sources(root,cfg):
    bound=read_json(root/'source_manifest.json')
    kind=evidence_kind(root/'inputs')
    if kind=='bound_research':
        validate_config(cfg)
    require(bound['config_sha256']==fingerprint(cfg),'bound configuration fingerprint')
    require(set(bound['sources'])==set(cfg['sources']),'source registry coverage')
    for name,registration in cfg['sources'].items():
        entry=bound['sources'][name]
        expected=registration['sha256']
        expected_path=Path(registration['path'])
        if not expected_path.is_absolute(): expected_path=REPO/expected_path
        require(Path(entry['path']).resolve()==expected_path.resolve(),'source path binding '+name)
        require(entry['sha256']==entry['expected_sha256']==expected,'source prior registration '+name)
        require(sha(entry['path'])==expected,'original source changed '+name)
    # Independently derive REQUIRED children from the registered, verified
    # parent. A self-declared list cannot omit or substitute this dependency.
    expected_children = {}
    if 'etf_manifest' in cfg['sources']:
        registration = cfg['sources']['etf_manifest']
        parent = Path(registration['path'])
        if not parent.is_absolute(): parent = contained(REPO,registration['path'])
        parent = parent.resolve()
        require(sha(parent)==registration['sha256'], 'registered ETF parent identity')
        digest = read_json(parent)['outputs']['unified_panel.parquet']
        require(isinstance(digest,str) and len(digest)==64, 'ETF child digest')
        child = contained(parent.parent,'unified_panel.parquet')
        require(sha(child)==digest, 'ETF derived dependency changed')
        expected_children['etf_manifest/unified_panel.parquet'] = dict(
            path=str(child),sha256=digest,expected_sha256=digest,
            matches_prior_registration=True,size_bytes=child.stat().st_size,
            parent_source='etf_manifest',parent_sha256=registration['sha256'],
            relative_path='unified_panel.parquet')
    require(bound.get('derived_dependencies',{})==expected_children, 'required derived dependency inventory differs')
    if kind=='bound_research':
        _bound_inventory(bound,cfg)
    else:
        _code_inventory(bound)
    for key in ('bundle','code'):
        group=bound[key];require(bool(group['files']),key+' identities absent')
        base=Path(group['path']) if key=='bundle' else REPO
        for name,digest in group['files'].items():
            path=Path(name) if key=='code' and Path(name).is_absolute() else contained(base,name)
            require(sha(path)==digest,key+' file identity '+name)
    read_json(root/'environment.json')


def read_inputs(folder,cfg):
    # Small engineering fixtures retain the dense reference path. The threshold
    # bounds the rectangle (not the stock universe or research history).
    schema=read_json(Path(folder)/'schema.json')
    if len(schema['dates'])*len(schema['codes']) <= 262144:
        return _read_inputs_dense(folder,cfg)
    from .audit_stream import read_inputs_stream
    return read_inputs_stream(folder,cfg)


def _read_inputs_dense(folder,cfg):
    folder=Path(folder);schema=read_json(folder/'schema.json')
    require(schema['schema_version']==1,'input schema version')
    kind=schema['evidence_kind']
    require(kind in ('synthetic_engineering','bound_research'),'input evidence kind')
    approved=read_json(REPO/'configs/q5-stock-bond-gold.json')
    validate_config(cfg if kind=='bound_research' else {**cfg,'sources':approved['sources']})
    dates=np.asarray(schema['dates'],dtype=np.int64);codes=schema['codes']
    require(len(dates)>252 and np.all(np.diff(dates)>0),'input date axis')
    require(codes==sorted(set(codes)),'input code order')
    if kind=='bound_research':
        require(int(cfg['start'].replace('-','')) in dates and dates[-1]==int(cfg['end'].replace('-','')),
                'bound research must cover full frozen evaluation calendar')
    calendar_evidence=read_json(folder/'calendar_audit.json')
    require(calendar_evidence['matched'] is True and calendar_evidence['deleted_observations']==0 and
            calendar_evidence['stock_observations']==len(dates) and
            calendar_evidence['stock_history_start']==int(dates[0]) and calendar_evidence['end']==int(dates[-1]),
            'calendar source evidence')
    tables={}
    for name in ('prices.parquet','quote_status.parquet','scores.parquet','states.parquet',
                 'calendar.csv','market_features.csv'):
        frame=pd.read_parquet(folder/name) if name.endswith('parquet') else pd.read_csv(folder/name,float_precision='round_trip')
        keys=schema['sort_keys'][name]
        require(not frame.duplicated(keys).any(),name+' duplicate keys')
        require(frame[keys].reset_index(drop=True).equals(frame.sort_values(keys)[keys].reset_index(drop=True)),
                name+' not in declared order')
        tables[name]=frame
    prices=tables['prices.parquet'];quotes=tables['quote_status.parquet']
    axis=pd.MultiIndex.from_product([dates,codes],names=['date','code'])
    require(prices.set_index(['date','code']).index.equals(axis),'price axes differ')
    require(quotes.set_index(['date','code']).index.equals(axis),'quote axes differ')
    require(not quotes.verified.any(),'uncertified quotes must remain explicit')
    for col in ('can_buy','can_sell'):
        require(pd.api.types.is_bool_dtype(quotes[col]),'quote flags must be boolean')
    matrix=prices.research_price.to_numpy().reshape(len(dates),len(codes))
    require(not np.isinf(matrix).any() and np.all(matrix[np.isfinite(matrix)]>0),'invalid research prices')
    classes=prices.groupby('code',sort=False)['class']
    require((classes.nunique()==1).all(),'asset class changes')
    expected_classes={c:'calibration' if c=='510300.SH' else 'gold' if c=='518880.SH' else
                      'treasury' if c in ('511010.SH','CBA00621') else 'stock' for c in codes}
    require(classes.first().to_dict()==expected_classes,'fixed instrument classes')
    require(prices.price_basis.notna().all() and (prices.price_basis.str.len()>0).all(),'price basis absent')
    require(set(prices.source_sha256)<=set(v['sha256'] for v in cfg['sources'].values()),'unbound price source')
    calendar=tables['calendar.csv']
    close(calendar.date,dates,'calendar axes')
    weeks=pd.to_datetime(dates.astype(str)).isocalendar()
    ids=list(zip(weeks.year,weeks.week))
    weekly=np.array([i==len(dates)-1 or ids[i]!=ids[i+1] for i in range(len(dates))])
    require(np.array_equal(calendar.is_weekly_signal.to_numpy(),weekly),'weekly schedule')
    close(calendar.execution_date.to_numpy(),np.r_[dates[1:],np.nan],'next observed execution date',nan=True)
    require((calendar.information_time==cfg['available_time']).all(),'information time')
    availability=pd.to_datetime(prices.available_at,utc=True)
    expected=pd.to_datetime(prices.date.astype(str)+' '+cfg['available_time'],utc=True)
    require((availability<=expected).all(),'price available after signal assumption')
    risk=np.zeros(matrix.shape,bool)
    valid=np.isfinite(matrix)&(matrix>0)
    for i in range(252,len(dates)):
        risk[i]=valid[i-252:i+1].all(axis=0)
    data=dict(root=folder.parent,schema=schema,dates=dates,codes=codes,prices=matrix,
                classes=classes.first().to_dict(),quotes=quotes.set_index(['date','code']),
                risk_eligible=risk,weekly=set(map(int,dates[weekly])),tables=tables)
    verify_quotes(data)
    return data


def verify_quotes(data):
    """Rebuild T02's unverified direction proxies from their raw fields."""
    original={}
    for code,group in data['quotes'].groupby(level='code',sort=False):
        j=data['codes'].index(code);q=group.droplevel('code');price=data['prices'][:,j]
        if data['classes'][code]=='stock':
            raw=q['close'].to_numpy(float)
            close(price,np.where(np.isfinite(raw)&(raw>0),raw,np.nan),'raw research close',nan=True)
            valid=np.ones(len(q),bool)
            for name in ('open','high','low','close','volume','amt'):
                values=q[name].to_numpy(float);valid&=np.isfinite(values)&(values>0)
            original[code]=valid.copy()
            low,high=q.low.to_numpy(float),q.high.to_numpy(float)
            valid&=(raw>=low*(1-1e-4))&(raw<=high*(1+1e-4))&(low<=high)
            change=q.pct_chg.to_numpy(float)
            direction=np.where(np.isfinite(change),change,raw-np.r_[np.nan,raw[:-1]])
            one=np.isclose(low,high,rtol=1e-8,atol=1e-8)
            up=one&((direction>0)|~np.isfinite(direction))
            down=one&((direction<0)|~np.isfinite(direction))
            buy,sell=valid&~up,valid&~down
            close(q.direction,direction,'quote price direction',nan=True)
            close(q.reason_bits,(~valid).astype(int)+2*up+4*down,'quote restriction bits',atol=0)
        elif code=='CBA00621':
            buy=sell=np.isfinite(price)&(price>0)
        else:
            buy=sell=(q.tradable.fillna(False).to_numpy(bool)&np.isfinite(q.volume_lots)&
                (q.volume_lots>0)&np.isfinite(q.amount_cny)&(q.amount_cny>0)&np.isfinite(price))
        require(np.array_equal(q.can_buy,buy) and np.array_equal(q.can_sell,sell),'independent quote flags '+code)
    stock=data['schema']['stock_codes']
    require(stock==sorted(original),'original stock axis')
    eligible=np.column_stack([original[c] for c in stock])
    first=max(0,int(np.searchsorted(data['dates'],20170101))-20)
    eligible[:first]=False
    data['original_eligible']=eligible


def verify_scores(data,cfg):
    if data.get('streaming'):
        from .audit_stream import verify_scores_stream
        return verify_scores_stream(data,cfg)
    return _verify_scores_dense(data,cfg)


def _verify_scores_dense(data,cfg):
    f=data['tables']['scores.parquet'];stock=data['schema']['stock_codes']
    require(stock==sorted(set(stock)) and all(data['classes'][c]=='stock' for c in stock),'score stock axes')
    ds=f.date.unique(); axis=pd.MultiIndex.from_product([ds,stock],names=['date','code'])
    require(f.set_index(['date','code']).index.equals(axis),'score rectangular axes')
    n=len(stock);shape=(len(ds),n)
    rows=np.searchsorted(data['dates'],ds)
    require(np.array_equal(data['dates'][rows],ds),'score dates absent from market')
    close(f.observation_row.to_numpy().reshape(shape),np.repeat(rows[:,None],n,axis=1),'score absolute row binding')
    order=data['schema']['model_order']
    require(set(order)=={'LightGBM','XGBoost','MLP'} and len(order)==3,'model order')
    weights={'LightGBM':.375,'XGBoost':.375,'MLP':.25}
    eligible=f.original_eligible.to_numpy().reshape(shape)
    require(eligible.dtype==bool,'original score eligibility')
    require(np.array_equal(eligible,data['original_eligible'][rows]),'independent original eligibility')
    raw=np.zeros(shape)
    for name in order:
        # Persisted model outputs are float32; the frozen blend promotes each
        # output before multiplication, matching original inference arithmetic.
        p=f[name].to_numpy(dtype=np.float64).reshape(shape)
        require(np.array_equal(p.astype(np.float32).astype(float),p,equal_nan=True),'predictions not original float32')
        require(np.array_equal(np.isfinite(p),eligible),'original score mask '+name)
        raw+=weights[name]*p
    close(f.raw_score.to_numpy().reshape(shape),raw,'model blend',nan=True)
    risk=data['risk_eligible'][np.ix_(rows,[data['codes'].index(c) for c in stock])]
    require(np.array_equal(f.risk_eligible.to_numpy().reshape(shape),risk),'risk history mask')
    current=data['prices'][np.ix_(rows,[data['codes'].index(c) for c in stock])]
    reasons=np.where(~np.isfinite(current),'missing_current_price',
                     np.where(risk,'complete_history','incomplete_contiguous_history'))
    require(np.array_equal(f.exclusion_reason.to_numpy().reshape(shape),reasons),'risk exclusion reasons')
    ready=risk.any(axis=1)&data['risk_eligible'][np.ix_(rows,[data['codes'].index(c) for c in ('511010.SH','518880.SH')])].all(axis=1)
    warm=f.warmup_only.to_numpy().reshape(shape)
    require(np.array_equal(warm,np.repeat((~ready)[:,None],n,axis=1)),'membership warmup')
    state=np.full(n,np.nan);prior=np.zeros(n,bool);started=False
    for i in range(len(ds)):
        if i==0 or rows[i]!=rows[i-1]+1:
            state[:]=np.nan;prior[:]=False
        for j in range(n):
            state[j]=raw[i,j] if not np.isfinite(state[j]) else (raw[i,j]*.125+state[j]*.875)
        close(f.ema_score.to_numpy().reshape(shape)[i],state,'EMA '+str(ds[i]),nan=True)
        rank=np.full(n,np.nan);q=np.zeros(n)
        if ready[i]:
            started=True;valid=risk[i]&np.isfinite(state);values=state[valid];size=len(values)
            require(size>0,'empty ready pool')
            base=rankdata(values,method='average')/size
            band=rankdata(-values,method='min')-1<size/5*cfg['membership_buffer']
            scores=rankdata(base+(prior[valid]&band),method='average')/size
            rank[valid]=scores
            # Allocate the last fifth's rank-interval overlap, including ties.
            lower=rankdata(scores,method='min')-1;upper=rankdata(scores,method='max')
            allocations=np.maximum(0.,upper-np.maximum(lower,.8*size))/(upper-lower)/(.2*size)
            q[valid]=allocations;prior=q>0
        else:
            require(not started,'readiness disappeared after first basket')
        close(f['rank'].to_numpy().reshape(shape)[i],rank,'buffered ranks '+str(ds[i]),nan=True)
        close(f.q5_weight.to_numpy().reshape(shape)[i],q,'Q5 membership '+str(ds[i]))
    return f.set_index(['date','code'])


def verify_states(data):
    s=data['tables']['states.parquet'];m=data['tables']['market_features.csv'].copy()
    close(m.date,data['dates'][1:],'market aggregate dates')
    stock=data['schema']['stock_codes'];cols=[data['codes'].index(c) for c in stock]
    price=data['prices'][:,cols]
    forward=price[1:]/price[:-1]-1
    first=max(0,int(np.searchsorted(data['dates'],20170101))-20)
    forward[:first]=np.nan
    valid=data['original_eligible'][1:]&np.isfinite(forward)
    count=valid.sum(axis=1);safe=np.where(count,count,np.nan)
    close(m.valid_stocks,count,'market eligible count')
    close(m.market_return,np.where(valid,forward,0.).sum(axis=1)/safe,'market source returns',nan=True)
    close(m.breadth,(valid&(forward<0)).sum(axis=1)/safe,'market source breadth',nan=True)
    wealth=(1+m.market_return).cumprod()
    m['market_wealth']=wealth
    m['volatility_20']=m.market_return.rolling(20).std(ddof=1)*np.sqrt(252.)
    m['drawdown_60']=1-wealth/wealth.rolling(60).max()
    m['down_breadth_5']=m.breadth.rolling(5).mean()
    complete=np.isfinite(m[FEATURES]).all(axis=1)
    start=np.flatnonzero(complete)[0];require(complete.iloc[start:].all(),'internal market features missing')
    m=m.iloc[start:].reset_index(drop=True)
    close(s.date,m.date,'HMM complete feature dates')
    for col in ['market_return','breadth','valid_stocks','market_wealth',*FEATURES]:
        close(s[col],m[col],'HMM derived '+col)
    features=m[FEATURES].to_numpy();ds=s.date.to_numpy()
    rules=np.full(len(s),np.nan)
    for i in range(252,len(s)):
        rules[i]=max(np.mean(features[i-252:i,:2]<=features[i,:2],axis=0))
    close(s.rule_score,rules,'causal rule percentiles',nan=True)
    fits=read_json(data['root']/'hmm_fits.json');require(isinstance(fits,list) and bool(fits),'HMM fits list')
    scheduled=[int(ds[i]) for i in range(504,len(ds)) if ds[i]//100!=ds[i-1]//100]
    require([x['refit_date'] for x in fits]==scheduled,'HMM monthly refit coverage')
    by_date={f['refit_date']:f for f in fits};active=None;posterior=None;cutoff=None
    red=False;high=calm=0
    for i,day in enumerate(ds):
        if int(day) in by_date:
            f=by_date[int(day)];begin=max(0,i-756)
            require(f['attempted_start']==int(ds[begin]) and f['attempted_cutoff']==int(ds[i-1])
                    and f['observations']==i-begin,'HMM causal fit window')
            require(f['attempted_seeds']==[7,19,42] and f['seed'] in (7,19,42),'HMM seed protocol')
            if f['status']=='ok':
                require(not f['retained_previous_fit'],'HMM successful retention flag')
                posterior=np.asarray(f['training_end_posterior'],float)
                close(f['candidate_training_end_posterior'],posterior,'training boundary')
                cutoff=int(ds[i-1]);active=f
            else:
                require(active is not None and f['retained_previous_fit'] and f['candidate_training_end_posterior'] is None,'HMM retained status')
                for key in ('transition','means','variance','scaler_center','scaler_scale','training_end_posterior'):
                    close(f[key],active[key],'retained HMM parameter '+key)
            require(f['active_cutoff']==cutoff,'HMM active cutoff')
            close(f['filter_initial_posterior'],posterior,'refit boundary')
        row=s.iloc[i]
        if active is None:
            require(row[PROBS].isna().all() and bool(row.warmup_only),'pre-fit state fabricated')
            continue
        transition=np.asarray(active['transition']);variance=np.asarray(active['variance'])
        require(np.all(transition>=0) and np.all(variance>0),'HMM parameter domain')
        close(transition.sum(axis=1),np.ones(3),'transition row sums')
        require(np.all(np.asarray(active['scaler_scale'])>0),'HMM scale')
        close(np.sum(posterior),1.,'filter boundary sum')
        value=(features[i]-active['scaler_center'])/np.asarray(active['scaler_scale'])
        logp=-.5*np.sum((value-active['means'])**2/variance+np.log(2*np.pi*variance),axis=1)
        posterior=(posterior@transition)*np.exp(np.maximum(logp-logp.max(),-700))
        posterior/=posterior.sum()
        close(row[PROBS].to_numpy(float),posterior,'independent HMM filter '+str(day),atol=2e-12)
        require(row.fit_cutoff==cutoff and cutoff<int(day) and not row.warmup_only,'HMM state cutoff')
        high=high+1 if rules[i]>=.9 else 0;calm=calm+1 if rules[i]<.85 else 0
        if rules[i]>=.9 and posterior[2]>=.5:red=True;cause='both'
        elif high>=3:red=True;cause='persistent_rule'
        elif red and calm<2:cause='red_continues'
        else:red=False;cause='rule_only' if rules[i]>=.9 else 'hmm_only' if posterior[2]>=.5 else 'quiet'
        level='red' if red else 'yellow' if rules[i]>=.9 or posterior[2]>=.5 else 'green'
        hmm=float(np.clip(posterior@[1,.85,.6],.6,1));hybrid=min(hmm,.75) if red else hmm
        require(row.alert==level and row.reason==cause,'HMM alert transition')
        close([row.hmm_stock,row.hybrid_stock,row.hybrid_bond,row.single_cap],
              [hmm,hybrid,1-hybrid,posterior@[.05,.04,.03]],'HMM policy caps')
    return s.set_index('date')


def audit_inputs(run: Path) -> dict:
    def check():
        root=Path(run);manifest(root);cfg=read_json(root/'config.json');sources(root,cfg)
        data=read_inputs(root/'inputs',cfg);verify_scores(data,cfg);verify_states(data)
        from .audit_risk import calibration
        budget=calibration(data,cfg)
        return dict(fixed_budget=budget,source_identity_verified=True,
                    limitation='Saved HMM parameters/boundaries checked; fitting and alpha inference are not rerun.')
    return checked_call('inputs',check,evidence_kind(Path(run)/'inputs'))
