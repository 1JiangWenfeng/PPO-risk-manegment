"""Summarize an existing audit, with descriptive charts and independent spot checks."""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import median
from audit_etf_data import SELECTED


def run(root: Path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False

    def read(name):
        with (root/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    def write(name, rows):
        with (root/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    universe=read('etf_universe');daily=read('daily_coverage');quality=read('quality_issues')
    quotes=read('selected_quotes');events=read('price_factor_events')
    bycode={x['code']:x for x in universe}
    qby=defaultdict(list)
    for x in quality:qby[x['issue']].append(json.loads(x['detail']))
    quote_dates=defaultdict(set)
    for x in quotes:quote_dates[x['code']].add(x['date'])
    calendar=[x['date'] for x in daily]; idx={d:i for i,d in enumerate(calendar)}
    selected_gaps={c:[d for d in calendar if bycode[c]['first_date']<=d<=bycode[c]['last_date'] and d not in ds]
                   for c,ds in quote_dates.items() if c in SELECTED}
    liq=[float(x['recent60_observations_median_amount_thousand'])*1000 for x in universe if x['present_last_date']=='True']
    details={
        'exchange_codes':dict(Counter(x['code'][-2:] for x in universe)),
        'codes_full_history':sum(int(x['rows'])==len(daily) for x in universe),
        'codes_with_interior_gaps':sum(int(x['missing_within_observed_span'])>0 for x in universe),
        'interior_gap_slots':sum(int(x['missing_within_observed_span']) for x in universe),
        'codes_not_on_latest_date':sum(x['present_last_date']!='True' for x in universe),
        'codes_less_than252_rows':sum(int(x['rows'])<252 for x in universe),
        'current_codes_less_than252_rows':sum(int(x['rows'])<252 and x['present_last_date']=='True' for x in universe),
        'missing_name_all_first_observation':all(x['date']==bycode[x['code']]['first_date'] for x in qby['missing_name']),
        'missing_name_codes':len({x['code'] for x in qby['missing_name']}),
        'pct_mismatch_first':min(x['date'] for x in qby['pct_vs_preclose_gt_0.0051pp']),
        'pct_max_error_pp':max(float(x['pct_max_error_pp']) for x in daily),
        'pct_errors_above1bp':sum(int(x['pct_error_gt1bp']) for x in daily),
        'raw_jumps_gt20pct_with_factor_change':sum(abs(float(x['raw_return']))>.2 and x['event']=='factor_change' for x in events),
        'raw_jumps_gt20pct_without_factor_change':sum(x['event']=='raw_gt20pct_without_factor_change' for x in events),
        'vwap_material_all_single_price':all(x['low']==x['high'] for x in qby['implied_vwap_material_outside_10pct']),
        'return_mismatches_all_adjacent_observed_market_days':all(idx[x['date']]-idx[x['previous_date']]==1 for x in qby['adj_return_vs_pct_gt50bp']),
        'current_median_of_recent60_median_amount_yuan':median(liq),
        'current_recent60_median_below_yuan':{str(t):sum(v<t for v in liq) for t in [1e6,1e7,1e8]},
        'selected_interior_gap_dates':selected_gaps,
    }
    # Independent checks use positional CSV parsing and decimal arithmetic.
    checks=[]
    for date in [calendar[0], '20260528', calendar[-1]]:
        path=next(Path(summary['source']).rglob(f'{date}@*.csv'))
        with path.open(encoding='utf-8-sig',newline='') as f:
            rr=list(csv.reader(f))
        expected=next(int(x['rows']) for x in daily if x['date']==date)
        assert len(rr)-1==expected
        for row in rr[1:]:
            assert abs(Decimal(row[6])-Decimal(row[7])-Decimal(row[8]))<=Decimal('.00011')
        checks.append({'date':date,'rows':expected,'row_count_and_decimal_change':'PASS'})
    sample=next(x for x in quotes if x['code']=='511010.SH' and x['date']==calendar[0])
    vw=Decimal(sample['amount_thousand'])*1000/(Decimal(sample['volume_lots'])*100)
    assert Decimal(sample['low'])-Decimal('.0051')<=vw<=Decimal(sample['high'])+Decimal('.0051')
    details['independent_checks']=checks
    details['decimal_vwap_511010_first_date']=str(vw)

    # Predeclared four illustrative products. Fixed development years, no ranking/selection.
    codes=['510300.SH','510500.SH','511010.SH','518880.SH']
    labels=['沪深300 ETF','中证500 ETF','国债 ETF','黄金 ETF']
    returns={c:{} for c in codes};last={}
    for x in quotes:
        c=x['code']
        if c not in codes:continue
        value=float(x['close'])*float(x['adj_factor'])
        if c in last and '20170101'<=x['date']<='20231231':
            old_date,old_value=last[c]
            assert idx[x['date']]-idx[old_date]==1
            returns[c][x['date']]=value/old_value-1
        last[c]=(x['date'],value)
    dates=sorted(set.intersection(*(set(returns[c]) for c in codes)))
    a=np.array([[returns[c][d] for c in codes] for d in dates]);corr=np.corrcoef(a,rowvar=False)
    risks=[{'code':c,'name':labels[i],'days':len(dates),'first_date':dates[0],'last_date':dates[-1],
            'daily_volatility':float(a[:,i].std(ddof=1)),
            'annualized_volatility_sqrt252':float(a[:,i].std(ddof=1)*np.sqrt(252))}
           for i,c in enumerate(codes)]
    write('illustrative_risk_2017_2023',risks)
    write('illustrative_correlation_2017_2023',[{'code':c,**{cc:float(corr[i,j]) for j,cc in enumerate(codes)}} for i,c in enumerate(codes)])
    details['illustrative_risk_scope']='2017-2023 adjusted-close proxy, not certified total returns or strategy backtest'
    details['illustrative_risks']=risks
    (root/'details.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(2,1,figsize=(12,8),layout='constrained')
    dates_plot=[datetime.strptime(x['date'],'%Y%m%d') for x in daily]
    axs[0].plot(dates_plot,[int(x['unique_codes']) for x in daily],color='#2364aa',lw=1.5)
    axs[0].set(title='本地 ETF 日线：每日有记录的代码数',ylabel='代码数')
    axs[0].grid(alpha=.2)
    years=summary['years'];axs[1].bar([x['year'] for x in years],[x['rows']/10000 for x in years],color='#30a78b')
    axs[1].set(title='年度记录量（2026 年仅截至 11 月 16 日）',ylabel='万条记录')
    axs[1].grid(axis='y',alpha=.2)
    fig.savefig(root/'coverage.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    im=axs[0].imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
    axs[0].set_xticks(range(4),labels,rotation=25,ha='right');axs[0].set_yticks(range(4),labels)
    for i in range(4):
        for j in range(4):axs[0].text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr[i,j])>.65 else 'black')
    axs[0].set_title('日收益代理的同期相关系数')
    fig.colorbar(im,ax=axs[0],shrink=.8)
    bars=axs[1].bar(labels,[x['annualized_volatility_sqrt252']*100 for x in risks],color=['#2364aa','#5995ce','#30a78b','#dba530'])
    axs[1].tick_params(axis='x',labelrotation=25);axs[1].set(ylabel='年化波动率（%）',title='日标准差 × √252')
    axs[1].bar_label(bars,fmt='%.2f');axs[1].set_ylim(0,max(x['annualized_volatility_sqrt252']*100 for x in risks)*1.15)
    fig.suptitle('2017—2023 年，四个示例 ETF；复权价格代理，仅描述数据，不是策略回测',fontsize=12)
    fig.savefig(root/'risk_structure.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in details.items() if k!='selected_interior_gap_dates'},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True)
    run(p.parse_args().audit)
