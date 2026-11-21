"""Read-only, offline full-file audit of a user supplied multi-asset ZIP.

Never extracts or executes packaged code; writes metadata/statistics only.
Requires pandas, numpy and openpyxl. All source provenance is package-declared.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sheet_rows(book, sheet):
    return [list(r) for r in book[sheet].iter_rows(values_only=True) if any(v is not None for v in r)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('E:/AI+风险管理/数据/多资产配置研究数据_整合版(1).zip'))
    ap.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'artifacts/data-audit/20261121-multiasset-zip')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    before = args.source.read_bytes()
    frames, members, workbooks = {}, [], {}
    with zipfile.ZipFile(io.BytesIO(before)) as z:
        bad = z.testzip()
        if bad:
            raise ValueError('CRC error: '+bad)
        payloads = {}
        for item in z.infolist():
            if item.is_dir():
                continue
            raw = z.read(item)
            relative = item.filename.split('/', 1)[1]
            name = Path(relative).name
            payloads[relative] = raw
            members.append(dict(path=relative, bytes=len(raw), compressed_bytes=item.compress_size,
                                sha256=digest(raw), suffix=Path(name).suffix.lower()))
            if name.endswith('.csv'):
                if name in frames:
                    raise ValueError('Duplicate basenames require explicit identities')
                frames[name] = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')
            if name.endswith('.xlsx'):
                book = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
                workbooks[name] = {s: sheet_rows(book,s) for s in book.sheetnames}
    field_dict = workbooks['06_数据清单.xlsx']['字段字典'][2:]
    lookup = {(r[1],r[2]):r for r in field_dict}
    declared = json.loads(next(v for k,v in payloads.items() if k.endswith('/integration_manifest.json')).decode('utf-8-sig'))
    hash_checks = [dict(path=r['final_path'],passed=r['final_path'] in payloads and digest(payloads[r['final_path']])==r['sha256'])
                   for r in declared['records'] if re.fullmatch(r'[0-9a-f]{64}',str(r.get('sha256','')))]
    tables, fields = [], []
    for name, frame in frames.items():
        datecol = next((c for c in ('日期','date','month') if c in frame), None)
        meta = dict(file=name, rows=len(frame), columns=len(frame.columns), fields=list(frame.columns),
                    table_kind='time_series' if datecol else 'download_status')
        if datecol:
            dates = pd.to_datetime(frame[datecol], errors='coerce')
            values = frame.drop(columns=[datecol, 'release_date'], errors='ignore')
            meta.update(date_field=datecol, frequency='monthly' if datecol=='month' else 'weekly' if 'Weekly' in name else 'daily',
                        start=str(frame[datecol].min()), end=str(frame[datecol].max()),
                        invalid_dates=int(dates.isna().sum()), duplicate_dates=int(dates.duplicated().sum()),
                        ascending=bool(dates.is_monotonic_increasing), weekends=None if datecol=='month' else int((dates.dt.dayofweek>=5).sum()),
                        complete_value_rows=int(values.notna().all(axis=1).sum()),
                        missing_cells=int(frame.isna().sum().sum()),
                        nulls={c:int(n) for c,n in frame.isna().sum().items() if n})
        tables.append(meta)
        for col in frame:
            s=frame[col]
            row=dict(file=name, field=col, dtype=str(s.dtype), missing=int(s.isna().sum()),
                     non_null=int(s.notna().sum()), unique=int(s.nunique(dropna=True)))
            d=lookup.get((name,col))
            if d:
                row.update(package_meaning=d[3], dictionary_missing_matches=int(d[4])==row['missing'],
                           dictionary_valid_matches=int(d[5])==row['non_null'])
            if pd.api.types.is_numeric_dtype(s) and s.notna().any():
                v=s.dropna().astype(float)
                row.update(min=float(v.min()),max=float(v.max()),mean=float(v.mean()),median=float(v.median()),
                           zero=int((v==0).sum()),nonfinite=int((~np.isfinite(v)).sum()))
            fields.append(row)
    ts=[r for r in tables if r['table_kind']=='time_series']
    groups=defaultdict(list)
    for item in members:
        groups[item['sha256']].append(item['path'])
    same=[v for v in groups.values() if len(v)>1]
    checks=[]
    def compare(label,actual,expected,atol=1e-9):
        actual,expected=actual.align(expected,join='outer')
        a,b=actual.to_numpy(dtype=float),expected.to_numpy(dtype=float)
        mask=np.isfinite(a)&np.isfinite(b)
        missing_equal=bool(np.array_equal(np.isnan(a),np.isnan(b)))
        residual=float(np.abs(a[mask]-b[mask]).max()) if mask.any() else 0.
        checks.append(dict(check=label,values_compared=int(mask.sum()),missing_mask_equal=missing_equal,
                           max_abs_residual=residual,tolerance=atol,passed=missing_equal and residual<=atol))
    def indexed(name):
        f=frames[name].copy()
        c='日期' if '日期' in f else 'date'
        return f.set_index(pd.to_datetime(f[c])).drop(columns=c)
    gov=indexed('02_China_Government_Bond_Yield.csv')
    ent=indexed('03_China_Enterprise_Bond_AAplus_3Y.csv')
    fx=indexed('04_USD_CNY_Central_Parity.csv')
    term=indexed('Derived_Term_Spread_10Y_1Y.csv')
    credit=indexed('Derived_Credit_Spread_AAplus_3Y.csv')
    compare('term_spread_from_10Y_minus_1Y',term['term_spread_pct_points'],gov['yield_10Y']-gov['yield_1Y'])
    compare('term_spread_bp',term['term_spread_bp'],term['term_spread_pct_points']*100)
    compare('credit_spread_from_AAplus3Y_minus_gov3Y',credit['credit_spread_pct_points'],ent['yield_pct']-gov['yield_3Y'])
    compare('credit_spread_bp',credit['credit_spread_bp'],credit['credit_spread_pct_points']*100)
    compare('fx_unit_divide_100',fx['cny_per_usd'],fx['mid_rate']/100)
    for name in ['06_China_CPI_Monthly.csv','07_China_PPI_Monthly.csv','08_China_Core_CPI_Monthly.csv']:
        f=frames[name]
        for col in f:
            if col.endswith('_index'):
                target=col[:-6] if col!='cpi_index' else 'cpi_yoy'
                if target in f:
                    compare(name+':'+target, f[target], f[col]-100)
    prices=indexed('NonStock_Daily_Prices.csv')
    returns=indexed('NonStock_Daily_Returns.csv')
    weekly=indexed('NonStock_Weekly_Prices.csv')
    wr=indexed('NonStock_Weekly_Returns.csv')
    asset_names=['01_CBond_NewComposite_Wealth.csv','02_518880_GoldETF_QFQ.csv','03_159980_NonferrousETF_QFQ.csv']
    asset_data=[indexed(n) for n in asset_names]
    raw_series=[f['指数值'] if '指数值' in f else f['收盘'] for f in asset_data]
    series={col:s.rename(col) for col,s in zip(prices.columns,raw_series)}
    start_daily={};start_weekly={};asset_stats=[]
    for col,s in series.items():
        compare('daily_prices:'+col, prices[col],s)
        compare('daily_returns:'+col,returns[col],s.pct_change(fill_method=None))
        w=s.groupby(s.index.to_period('W-FRI')).tail(1)
        compare('weekly_prices:'+col,weekly[col],w)
        compare('weekly_returns:'+col,wr[col],w.pct_change(fill_method=None))
        start_daily[col]=pd.Series(s.index,index=s.index).shift(1)
        start_weekly[col]=pd.Series(w.index,index=w.index).shift(1)
        r=s.pct_change(fill_method=None)
        asset_stats.append(dict(asset=col,observations=len(s),min=float(s.min()),max=float(s.max()),
                                first=float(s.iloc[0]),last=float(s.iloc[-1]),
                                min_observation_return=float(r.min()),max_observation_return=float(r.max()),
                                abs_return_gt_5pct=int((r.abs()>.05).sum()),
                                jumps=[dict(date=str(d.date()),return_decimal=float(v)) for d,v in r[r.abs()>.05].items()]))
    alignment={}
    for label,matrix,starts in [('daily',returns,start_daily),('weekly',wr,start_weekly)]:
        common=matrix.dropna().index
        prior=pd.DataFrame(starts).reindex(common)
        bad=prior.nunique(axis=1)>1
        alignment[label]=dict(complete_rows=len(common),different_return_start_rows=int(bad.sum()),
             mismatch_rows=[{'end':str(d.date()),'starts':{c:str(prior.loc[d,c].date()) for c in prior}} for d in prior.index[bad]])
    byweek=weekly.groupby(weekly.index.to_period('W-FRI')).size()
    alignment['weekly'].update(unique_week_bins=int(len(byweek)),multi_row_weeks={str(k):int(v) for k,v in byweek.items() if v>1},
                              last_partial_week=str(weekly.index.max().date()),
                              noncomplete_price_rows=[dict(date=str(d.date()),available=list(weekly.columns[weekly.loc[d].notna()])) for d in weekly.index[weekly.isna().any(axis=1)]])
    # Synchronous endpoint return construction for audit only; never write a new training matrix.
    synchronous=prices.dropna().pct_change(fill_method=None).dropna()
    difference=returns.loc[synchronous.index,prices.columns[0]]-synchronous.iloc[:,0]
    worst=difference.abs().idxmax()
    alignment['daily']['bond_max_difference_vs_common_endpoint_return']=float(difference.abs().max())
    alignment['daily']['max_difference_example']=dict(date=str(worst.date()),
        original_bond_return=float(returns.loc[worst,prices.columns[0]]),
        common_endpoint_bond_return=float(synchronous.loc[worst,prices.columns[0]]),difference_bp=float(difference.loc[worst]*10000))
    quality_etf=[]
    for name,f in zip(asset_names[1:],asset_data[1:]):
        ret=f['收盘'].pct_change(fill_method=None)*100
        vwap=f['成交额']/(f['成交量']*100)
        quality_etf.append(dict(file=name,ohlc_inconsistency=int(((f['最高']<f[['开盘','收盘','最低']].max(axis=1))|(f['最低']>f[['开盘','收盘','最高']].min(axis=1))).sum()),
            nonpositive_price=int((f[['开盘','收盘','最高','最低']]<=0).sum().sum()),
            negative_volume_or_amount=int(((f['成交量']<0)|(f['成交额']<0)).sum()),
            max_pct_change_error_percentage_points=float((ret-f['涨跌幅']).abs().max()),
            inferred_vwap_to_close_median=float((vwap/f['收盘']).median()),
            volume_zero=int((f['成交量']==0).sum())))
    datesets={n:set(indexed(n).index) for n in ['SHIBOR_7D.csv','02_China_Government_Bond_Yield.csv','03_China_Enterprise_Bond_AAplus_3Y.csv','04_USD_CNY_Central_Parity.csv']}
    common=set.intersection(*datesets.values())
    calendar=dict(macro_common_days=len(common),
                  bond_only_dates=[str(d.date()) for d in prices.index[prices.iloc[:,1].isna()]],
                  government_minus_shibor=[str(d.date()) for d in sorted(datesets['02_China_Government_Bond_Yield.csv']-datesets['SHIBOR_7D.csv'])])
    current = args.source.read_bytes()
    assert current == before, 'Source archive changed during audit'
    result=dict(source=str(args.source),archive_bytes=len(before),source_sha256=digest(before),source_unchanged=True,zip_crc_passed=True,
       files=len(members),uncompressed_bytes=sum(m['bytes'] for m in members),extensions=dict(Counter(m['suffix'] for m in members)),
       time_series_files=len(ts),time_series_rows=sum(r['rows'] for r in ts),all_csv_rows=sum(len(f) for f in frames.values()),
       file_field_pairs=sum(r['columns'] for r in ts),duplicate_byte_groups=same,
       dictionary_pairs=len(field_dict),unique_time_series_field_names=len(set(c for r in ts for c in r['fields'])),
       dictionary_count_checks_passed=all(r.get('dictionary_missing_matches',True) and r.get('dictionary_valid_matches',True) for r in fields),
       packaged_manifest_hash_checks=hash_checks,
       manifest_without_concrete_hash=[r['final_path'] for r in declared['records'] if not re.fullmatch(r'[0-9a-f]{64}',str(r.get('sha256','')))],
       tables=tables,formula_checks=checks,asset_statistics=asset_stats,etf_quality=quality_etf,alignment=alignment,calendar=calendar,
       full_file_audit=True,external_sources_revalidated=False,packaged_code_executed=False,training_or_backtest=False)
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (args.output/'workbook_evidence.json').write_text(json.dumps(workbooks,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    pd.DataFrame(members).to_csv(args.output/'archive_inventory.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(tables).drop(columns=['fields','nulls'],errors='ignore').to_csv(args.output/'table_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fields).to_csv(args.output/'field_profile.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(checks).to_csv(args.output/'formula_checks.csv',index=False,encoding='utf-8-sig')
    mismatches=pd.DataFrame([dict(frequency=k,end=r['end'],**r['starts']) for k in ['daily','weekly'] for r in alignment[k]['mismatch_rows']])
    mismatches.to_csv(args.output/'return_horizon_mismatches.csv',index=False,encoding='utf-8-sig')
    translations={'file':'文件名','rows':'行数','columns':'列数','table_kind':'表类型','date_field':'日期字段',
        'frequency':'频率','start':'起始','end':'结束','invalid_dates':'无效日期数','duplicate_dates':'重复日期数',
        'ascending':'日期升序','weekends':'周末观测数','complete_value_rows':'业务值完整行数（不含发布日期）',
        'missing_cells':'空单元格数','field':'字段','dtype':'读取类型','missing':'空值数','non_null':'非空数',
        'unique':'不同值数','package_meaning':'包内字段含义/单位','min':'最小值','max':'最大值','mean':'平均值',
        'median':'中位数','zero':'零值数','nonfinite':'非有限数','dictionary_missing_matches':'与原字典空值数一致',
        'dictionary_valid_matches':'与原字典非空数一致','check':'公式检查','values_compared':'比较值数',
        'missing_mask_equal':'空值位置一致','max_abs_residual':'最大绝对差','tolerance':'容差','passed':'通过'}
    with pd.ExcelWriter(args.output/'数据审计汇总.xlsx',engine='openpyxl') as writer:
        pd.DataFrame([{'项目':'解释','值':'只读全量核验；表行数不是独立训练样本；语义依据包内资料；未重新核实官方源'},
                      {'项目':'ZIP SHA256','值':digest(before)},
                      {'项目':'文件/时间序列','值':f'{len(members)}/{len(ts)}'},
                      {'项目':'时序行数合计','值':result['time_series_rows']},
                      {'项目':'日/周完整收益区间错位行数','值':f'{alignment["daily"]["different_return_start_rows"]}/{alignment["weekly"]["different_return_start_rows"]}'},
                      {'项目':'源文件','值':str(args.source)}]).to_excel(writer,sheet_name='说明',index=False)
        pd.DataFrame(tables).drop(columns=['fields','nulls'],errors='ignore').rename(columns=translations).to_excel(writer,sheet_name='逐表统计',index=False)
        pd.DataFrame(fields).rename(columns=translations).to_excel(writer,sheet_name='字段含义与统计',index=False)
        pd.DataFrame(checks).rename(columns=translations).to_excel(writer,sheet_name='公式复核',index=False)
        mismatches.rename(columns={'frequency':'频率','end':'共同结束日',**{c:c+'：收益起点' for c in series}}).to_excel(writer,sheet_name='收益区间错位',index=False)
        for sheet in writer.book:
            sheet.freeze_panes='B2';sheet.auto_filter.ref=sheet.dimensions
            for cell in sheet[1]:
                cell.font=Font(color='FFFFFF',bold=True)
                cell.fill=PatternFill('solid',fgColor='17364A')
                cell.alignment=Alignment(vertical='center',wrap_text=True)
            sheet.row_dimensions[1].height=32
            for column in sheet.columns:
                header=str(column[0].value)
                sheet.column_dimensions[column[0].column_letter].width=(50 if header in ['文件名','公式检查','包内字段含义/单位','值'] else 33 if '收益起点' in header or header=='字段' else 18)
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment=Alignment(vertical='top',wrap_text=True)
                    if cell.row%2==0:cell.fill=PatternFill('solid',fgColor='EEF5F7')
    print(json.dumps(dict(files=len(members),time_series=len(ts),rows=result['time_series_rows'],
        formula_checks=len(checks),formula_passed=sum(c['passed'] for c in checks),
        manifest_hashes=len(hash_checks),manifest_hashes_passed=sum(c['passed'] for c in hash_checks),
        daily_horizon_mismatches=alignment['daily']['different_return_start_rows'],
        weekly_horizon_mismatches=alignment['weekly']['different_return_start_rows'],
        source_unchanged=True,output=str(args.output)),ensure_ascii=False))


if __name__=='__main__':
    main()
