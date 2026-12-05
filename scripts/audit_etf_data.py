"""Read-only streaming ETF CSV audit; no strategy fitting or source modification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from statistics import median

FIELDS = ['交易日期', 'TS代码', '证券名称（当日记录或已采集历史快照）',
          '开盘价(元)', '最高价(元)', '最低价(元)', '收盘价(元)', '昨收盘价(元)',
          '涨跌额(元)', '涨跌幅(%)', '成交量(手)', '成交额(千元)', '复权因子']
NUM = FIELDS[3:]
SELECTED = {'511010.SH', '511260.SH', '511090.SH', '511020.SH', '511380.SH',
            '518880.SH', '159934.SZ', '159937.SZ', '518800.SH', '510300.SH',
            '510500.SH', '512100.SH', '510880.SH', '513100.SH', '513500.SH',
            '511880.SH', '159001.SZ', '511990.SH'}


def category(name):
    if '黄金' in name and any(x in name for x in ['股', '产业']): return '黄金股票名称匹配'
    if '黄金' in name: return '黄金商品名称匹配'
    if '国债' in name and '政金' not in name: return '国债名称匹配'
    if '现金流' in name or name in ['现金流基', '500现金']: return '现金流股票名称匹配'
    if any(x in name for x in ['货币', '快线', '快钱', '日利', '添益', '保证金']):
        return '货币现金名称匹配'
    if any(x in name for x in ['债', '城投']): return '其他债券名称匹配'
    if any(x in name for x in ['原油', '豆粕', '有色金属期货', '能源化工']): return '其他商品名称匹配'
    if any(x in name for x in ['港', '恒生', '纳指', '纳斯达克', '标普', '日经', '德国', '法国', '美国', '沙特', '东南亚', '亚太']):
        return '跨境名称匹配'
    return '其他及待分类'


def dump_csv(path, records, fields=None):
    if not records and fields is None: return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(records[0]))
        w.writeheader(); w.writerows(records)


def run(source, output, stock_calendar=None):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Audit output must be outside source tree')
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(source.rglob('*.csv'))
    manifest, daily, selected, events, quality = [], [], [], [], []
    schemas, encodings, issues = Counter(), Counter(), Counter()
    missing, invalid, zero, negative = Counter(), Counter(), Counter(), Counter()
    sums, mins, maxs, counts = defaultdict(float), {}, {}, Counter()
    stats, examples = {}, defaultdict(list)
    year_rows, year_codes = Counter(), defaultdict(set)
    file_dates = set()
    total = 0

    def issue(key, record):
        issues[key] += 1
        if len(examples[key]) < 8: examples[key].append(record)
        if key != 'name_contains_delisted':
            quality.append({'issue':key, 'date':record['date'], 'code':record['code'],
                            'detail':json.dumps(record,ensure_ascii=False)})

    for fi, p in enumerate(files):
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        encoding = 'utf-8-sig'
        try: content = raw.decode(encoding)
        except UnicodeDecodeError:
            encoding = 'gb18030'; content = raw.decode(encoding)
        encodings[encoding] += 1
        reader = csv.DictReader(io.StringIO(content))
        schemas[tuple(reader.fieldnames or [])] += 1
        date = p.name[:8]
        datetime.strptime(date, '%Y%m%d')
        if date in file_dates: raise ValueError('Duplicate file date requires explicit global deduplication')
        file_dates.add(date)
        rows = 0; seen = set(); total_amt = 0.; active = 0; nonpositive_vol = 0
        pct_max_error=0.; pct_ge1bp=0; pct_digits=Counter(); missing_names=0
        for row in reader:
            total += 1; rows += 1
            code = row.get(FIELDS[1], ''); name = row.get(FIELDS[2], '')
            rec = {'date': date, 'code': code, 'name': name}
            if not name:
                issue('missing_name',rec); missing_names += 1
            if row.get(FIELDS[0]) != date: issue('row_filename_date_mismatch', rec)
            if not re.fullmatch(r'\d{6}\.(SH|SZ)', code): issue('invalid_code', rec)
            if code in seen: issue('duplicate_date_code', rec)
            seen.add(code)
            if None in row or any(v is None for v in row.values()): issue('ragged_csv_row', rec)
            vals = {}
            for col in FIELDS:
                if row.get(col, '') in ('', None, 'NA', 'NaN', 'nan', 'null', '--'):
                    missing[col] += 1
            for col in NUM:
                try:
                    val = float(row.get(col, ''))
                    if not math.isfinite(val): raise ValueError()
                    vals[col] = val
                except (TypeError, ValueError):
                    invalid[col] += 1; vals[col] = None; continue
                zero[col] += val == 0; negative[col] += val < 0
                counts[col] += 1; sums[col] += val
                mins[col] = min(mins.get(col, val), val); maxs[col] = max(maxs.get(col, val), val)
            if any(v is None for v in vals.values()):
                issue('row_nonfinite_numeric', rec); continue
            o,h,l,c,pre,chg,pct,vol,amt,adj = [vals[x] for x in NUM]
            year_rows[date[:4]] += 1; year_codes[date[:4]].add(code)
            st = stats.setdefault(code, {'first':date,'last':date,'rows':0,'first_name':name,
                'latest_name':name,'names':set(),'zero_volume':0,'zero_amount':0,'bad_ohlc':0,
                'factor_changes':0,'pct_mismatch':0,'adj_return_mismatch':0,
                'recent_amount':deque(maxlen=60),'recent_volume':deque(maxlen=60),
                'dates':set(),'last_record':None,'max_abs_raw_return':0.})
            old = st['last_record']
            st['rows'] += 1; st['last'] = date; st['latest_name'] = name
            st['names'].add(name); st['dates'].add(date)
            st['zero_volume'] += vol <= 0; st['zero_amount'] += amt <= 0
            st['recent_amount'].append(amt); st['recent_volume'].append(vol)
            nonpositive_vol += vol <= 0; active += vol > 0 and amt > 0; total_amt += amt
            if any(x <= 0 for x in [o,h,l,c,pre]): issue('nonpositive_price', rec)
            if adj <= 0: issue('nonpositive_adj_factor', rec)
            bad = min(o,c) < l-1e-8 or max(o,c) > h+1e-8 or l > h+1e-8
            if bad: issue('ohlc_bounds', dict(rec,open=o,high=h,low=l,close=c)); st['bad_ohlc'] += 1
            if vol < 0 or amt < 0: issue('negative_volume_amount', rec)
            if (vol == 0) != (amt == 0): issue('volume_amount_zero_disagree', rec)
            if pre > 0:
                pdiff = abs((c/pre-1)*100-pct)
                pct_max_error=max(pct_max_error,pdiff)
                pct_ge1bp += pdiff > .01+1e-9
                pct_digits[len(row[NUM[6]].partition('.')[2])] += 1
                cdiff = abs(c-pre-chg)
                if pdiff > .0051:
                    issue('pct_vs_preclose_gt_0.0051pp', dict(rec,error_pp=pdiff,pct=pct,formula=(c/pre-1)*100)); st['pct_mismatch'] += 1
                if cdiff > .00011: issue('change_vs_prices_gt_0.00011yuan',dict(rec,error=cdiff))
            if vol > 0 and amt > 0 and l > 0:
                # Header units: amount thousand yuan, volume 100-share lots.
                vwap = 10*amt/vol
                if vwap < l-.0051 or vwap > h+.0051:
                    issue('implied_vwap_outside_hilo_tol_0.0051yuan',dict(rec,vwap=vwap,low=l,high=h,volume=vol,amount=amt))
                if vwap < .9*l or vwap > 1.1*h:
                    issue('implied_vwap_material_outside_10pct', dict(rec,vwap=vwap,low=l,high=h))
            if '退市' in name: issue('name_contains_delisted',rec)
            if old and c > 0 and old['close'] > 0 and adj > 0 and old['adj_factor'] > 0:
                rr = c/old['close']-1; ar=c*adj/(old['close']*old['adj_factor'])-1
                st['max_abs_raw_return']=max(st['max_abs_raw_return'],abs(rr))
                factor_change=abs(adj/old['adj_factor']-1)>1e-9
                st['factor_changes'] += factor_change
                evt=dict(rec,previous_date=old['date'],previous_close=old['close'],close=c,
                    pre_close=pre,pct_chg=pct,raw_return=rr,adj_return=ar,
                    factor_ratio=adj/old['adj_factor'])
                if factor_change:
                    issues['adj_factor_change_rows'] += 1; events.append(dict(evt,event='factor_change'))
                if abs(rr)>.2:
                    issue('raw_return_abs_gt20pct',evt)
                    if not factor_change: events.append(dict(evt,event='raw_gt20pct_without_factor_change'))
                if abs(ar-pct/100)>.005:
                    issue('adj_return_vs_pct_gt50bp',evt);st['adj_return_mismatch'] += 1
                if abs(pre-old['close'])>.00011: issue('preclose_diff_previous_observed_close',evt)
            record=dict(rec,open=o,high=h,low=l,close=c,pre_close=pre,pct_chg=pct,
                        volume_lots=vol,amount_thousand=amt,adj_factor=adj)
            if code in SELECTED or '国债' in name or '黄金' in name: selected.append(record)
            st['last_record']=record
        manifest.append({'path':str(p.relative_to(source)),'bytes':len(raw),'sha256':digest,'rows':rows,'encoding':encoding})
        daily.append({'date':date,'rows':rows,'unique_codes':len(seen),'positive_volume_amount':active,
                      'nonpositive_volume':nonpositive_vol,'amount_thousand':total_amt,
                      'missing_names':missing_names,'pct_max_error_pp':pct_max_error,
                      'pct_error_gt1bp':pct_ge1bp,'pct_decimal_digits':json.dumps(dict(pct_digits))})
        if (fi+1)%400==0:print(f'files={fi+1}/{len(files)}, rows={total}',flush=True)

    dates=sorted(file_dates); date_index={d:i for i,d in enumerate(dates)}
    universe=[]
    for code,st in stats.items():
        expected=date_index[st['last']]-date_index[st['first']]+1
        universe.append({'code':code,'first_date':st['first'],'last_date':st['last'],
            'rows':st['rows'],'expected_observed_market_dates':expected,
            'missing_within_observed_span':expected-len(st['dates']),
            'first_name':st['first_name'],'latest_name':st['latest_name'],
            'name_versions':len(st['names']),'names':' | '.join(sorted(st['names'])),
            'heuristic_category':category(st['latest_name']), 'present_last_date':st['last']==dates[-1],
            'zero_volume_days':st['zero_volume'],'zero_amount_days':st['zero_amount'],
            'bad_ohlc_days':st['bad_ohlc'],'factor_change_days':st['factor_changes'],
            'pct_mismatch_days':st['pct_mismatch'],'adj_return_mismatch_days':st['adj_return_mismatch'],
            'recent60_observations_median_amount_thousand':median(st['recent_amount']),
            'max_abs_raw_return':st['max_abs_raw_return']})
    years=[]
    for y in sorted(year_rows):
        ds=[x for x in daily if x['date'].startswith(y)]
        years.append({'year':y,'files':len(ds),'rows':year_rows[y],'unique_codes':len(year_codes[y]),
             'first_date':ds[0]['date'],'last_date':ds[-1]['date'],
             'first_day_codes':ds[0]['unique_codes'],'last_day_codes':ds[-1]['unique_codes'],
             'min_daily_codes':min(x['unique_codes'] for x in ds),'max_daily_codes':max(x['unique_codes'] for x in ds)})
    category_stats=[]
    for cat in sorted(set(x['heuristic_category'] for x in universe)):
        us=[x for x in universe if x['heuristic_category']==cat]
        category_stats.append({'category':cat,'historical_codes':len(us),'latest_codes':sum(x['present_last_date'] for x in us),
                               'rows':sum(x['rows'] for x in us)})
    calendar={}
    if stock_calendar:
        import pyarrow.parquet as pq
        st_dates=set()
        for b in pq.ParquetFile(stock_calendar).iter_batches(batch_size=100000,columns=['trade_date']):
            st_dates.update(str(x) for x in b.column(0).unique().to_pylist())
        overlap_dates={d for d in dates if min(st_dates)<=d<=max(st_dates)}
        calendar={'stock_min':min(st_dates),'stock_max':max(st_dates),'stock_dates':len(st_dates),
                  'stock_dates_absent_etf_files':sorted(st_dates-file_dates),
                  'etf_dates_absent_stock_within_overlap':sorted(overlap_dates-st_dates)}
    # Second full read verifies byte-for-byte preservation during audit.
    changed=[m['path'] for m in manifest if hashlib.sha256((source/m['path']).read_bytes()).hexdigest()!=m['sha256']]
    schema_records=[{'columns':list(k),'files':v} for k,v in schemas.items()]
    summary={'source':str(source),'audit_scope':'all dates descriptive data quality only; no model selection',
       'files':len(files),'bytes':sum(x['bytes'] for x in manifest),'rows':total,
       'codes':len(stats),'first_date':dates[0],'last_date':dates[-1],'latest_codes':daily[-1]['unique_codes'],
       'schemas':schema_records,'encodings':dict(encodings),'issues':dict(issues),'examples':dict(examples),
       'fields':[{ 'field':c,'missing':missing[c],'invalid_numeric':invalid[c], 'zero':zero[c],
                   'negative':negative[c],'min':mins.get(c),'max':maxs.get(c),
                   'mean':sums[c]/counts[c] if counts[c] else None} for c in FIELDS],
       'years':years,'categories_heuristic':category_stats,'calendar_comparison':calendar,
       'source_changed_files':changed,'source_hashes_verified':not changed,
       'manifest_sha256':hashlib.sha256(json.dumps(manifest,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,data in [('source_manifest',manifest),('daily_coverage',daily),('year_summary',years),
                       ('etf_universe',universe),('selected_quotes',selected),('price_factor_events',events),
                       ('categories_heuristic',category_stats),('quality_issues',quality)]: dump_csv(output/f'{name}.csv',data)
    print(json.dumps({k:summary[k] for k in ['files','rows','codes','first_date','last_date','latest_codes','issues','calendar_comparison','source_hashes_verified']},ensure_ascii=False),flush=True)
    if changed: raise RuntimeError('Source files changed during audit')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stock-calendar',type=Path)
    a=p.parse_args();run(a.source,a.output,a.stock_calendar)
