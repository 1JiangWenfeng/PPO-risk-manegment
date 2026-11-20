"""Direct G0/G1 descriptive report; no relabelled legacy report artefact."""
from pathlib import Path
from datetime import date
import warnings
import numpy as np
import polars as pl
from .trend_report import _load, _clean, classify_delta
from .risk_report import paired_intervals
from ..etf.artifacts import read_json, atomic_json


def actual_duplicates(account,signals):
    """Classify positive equity positions using the latest available signal only."""
    result=[]
    for day in sorted({p['date'] for p in account['positions']}):
        past=[s for s in signals if s['signal_date']<=day]
        membership={g:c['cluster_id'] for c in past[-1]['clusters'] for g in c['members']} if past else {}
        counts={}; unknown=[]
        for p in account['positions']:
            if p['date']!=day or p['asset_type']!='equity' or float(p['value'])<=0: continue
            g=p['group_id']
            if g not in membership: unknown.append(p['ts_code'])
            else: counts.setdefault(membership[g],[]).append(p['ts_code'])
        result.append(dict(date=day,duplicate_clusters={k:v for k,v in counts.items() if len(v)>1},unknown_codes=sorted(unknown)))
    return result


def report(out,cfg,roots):
    out=Path(out)
    if cfg['arms']!=['G0','G1'] or cfg['internal_arms']!={'T0':'G0','T1':'G1'} or cfg['costs']!=['0.0005']: raise ValueError('fixed_cluster_report_contract')
    if cfg['bootstrap']!=dict(replicates=1000,block=20,seed=20261119): raise ValueError('fixed_bootstrap')
    accounts={}; frozen={}; metrics=[]; returns={}
    for name,slot in [('G0','T0'),('G1','T1'),('B4','B4'),('B6','B6')]:
        a,f,m=_load(Path(roots[name.lower()]) if name.startswith('B') else out,slot,cfg,name.startswith('B'))
        accounts[name]=a; frozen[name]=f; metrics.append(m.with_columns(pl.lit(name).alias('account')))
        nav=np.array([float(r['nav']) for r in a['ledger']])
        if not np.isfinite(nav).all() or np.any(nav<=0): raise ValueError('invalid_nav')
        returns[name]=nav/np.r_[float(f['initial_cash']),nav[:-1]]-1
        for key in ['days','schedule','unit_step']:
            if f[key]!=frozen['G0'][key]: raise ValueError('paired_identity:'+key)
    comparisons=[]
    for a,b,kind in [('G0','B4','score'),('G1','G0','risk'),('G1','B6','score')]:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='All-NaN slice encountered')
            interval=paired_intervals(returns[a],returns[b],cfg['bootstrap'])
        comparisons.append(dict(new=a,reference=b,comparison=kind,classification=classify_delta(interval['delta_sharpe'],interval['delta_cvar'],kind),**interval))
    evidence=read_json(out/'cluster-evidence.json'); signals=evidence['signals']
    decisions=read_json(out/'T1__cost_0.0005/decisions.json'); risk=read_json(out/'T1__cost_0.0005/risk-audit.json')
    expected=[r['signal_date'] for r in frozen['G1']['schedule']]
    if len(expected)!=cfg['expected_signals'] or any([r['signal_date'] for r in rows]!=expected for rows in [signals,decisions,risk]): raise ValueError('report_signal_dates')
    scales=[float(d['scale']) for d in decisions]
    if not np.isfinite(scales).all() or any(s<0 or s>1 for s in scales): raise ValueError('report_scales')
    diagnostics=[dict(signal_date=s['signal_date'],candidates=len(s['candidates']),clusters=len(s['clusters']),selected=len(s['selected']),same_cluster_skips=sum(v=='same_cluster' for v in s['reasons'].values()),changed=s['selected']!=s['original_top3'],added=s['added'],removed=s['removed']) for s in signals]
    execution={}
    for name,a in accounts.items():
        fills=[f for f in a['fills'] if f['status']=='filled']; rejected=[f for f in a['fills'] if f['status']=='rejected']
        duplicates=actual_duplicates(a,signals)
        execution[name]=dict(filled=len(fills),rejected=len(rejected),other_receipts=len(a['fills'])-len(fills)-len(rejected),fees=sum(float(f['fee']) for f in fills),duplicate_position_days=sum(bool(d['duplicate_clusters']) for d in duplicates),unknown_position_days=sum(bool(d['unknown_codes']) for d in duplicates),actual_cluster_duplicates=duplicates)
    risk_summary=dict(signals=len(risk),triggers=sum(s<1 for s in scales),scale_quantiles=np.quantile(scales,[0,.25,.5,.75,1]).tolist(),target_violations=sum(r['target_violation'] for r in risk),actual_violations=sum(r['actual_violation'] for r in risk),max_target_excess=max([0.]+[r['target_cvar']-r['budget'] for r in risk]),max_actual_excess=max([0.]+[r['actual_cvar']-r['budget'] for r in risk]))
    full=pl.concat(metrics,how='diagonal_relaxed'); full.write_parquet(out/'metrics.parquet')
    pl.DataFrame([{k:v for k,v in r.items() if not isinstance(v,list)} for r in comparisons]).write_csv(out/'comparison.csv')
    atomic_json(out/'paired-bootstrap.json',_clean(comparisons))
    summary=_clean(dict(mode='local_research_unverified',data_certified=False,promotion_allowed=False,completed_fits=0,comparisons=comparisons,metrics=full.to_dicts(),cluster_diagnostics=diagnostics,execution=execution,risk=risk_summary))
    atomic_json(out/'summary.json',summary); _plots(out,accounts,decisions,risk)
    lines=['# ETF滚动聚类去重C1分层报告','','已看开发期、非盲、数据未认证，不晋升。保留原九因子评分，0拟合；每边5bp。',
        '固定比较：G0/B4选券增量、G1/G0风险增量、G1/B6综合效果。综合结果不覆盖模块负结果。',
        '相关阈值0.80、60交易日、complete linkage、每簇最多一组、最多三组；没有搜索。',
        '20日循环配对区块、1000次、种子20261119；区间只作描述性不确定性。','',
        '|比较|点估计分类|夏普差及95%区间|CVaR差及95%区间|','|---|---|---|---|']
    for r in comparisons: lines.append(f'|{r["new"]}/{r["reference"]}|{r["classification"]}|{r["delta_sharpe"]:.5f} {r["sharpe_ci95"]}|{r["delta_cvar"]:.6f} {r["cvar_ci95"]}|')
    lines+=['','全期和逐年收益、夏普、实现日CVaR95、回撤、股票/国债/现金仓位、费用、换手见下表及metrics.parquet。','','|账户|期间|年化净收益|夏普|CVaR95|回撤|股票|国债|现金|费用|年化换手|','|---|---|---|---|---|---|---|---|---|---|---|']
    for r in full.to_dicts():
        vals=[r.get(k) for k in ['annualized_return','sharpe','cvar_loss','max_drawdown','mean_equity_exposure','mean_treasury_exposure','mean_cash_exposure','fees','annualized_turnover']]
        lines.append('|'+r['account']+'|'+r['period']+'|'+'|'.join('undefined' if v is None or not np.isfinite(v) else f'{v:.6f}' for v in vals)+'|')
    changed=sum(d['changed'] for d in diagnostics)
    lines+=['',f'选券改变 {changed}/{len(signals)} 期；干预较少时结论只适用于该固定设置，不能外推聚类普遍有效或无效。',
        '逐期候选/簇/入选数、同簇跳过、原Top3变化见summary.json。实际旧仓按最近信号可分类组计重复，未知组单独记录；目标去重不保证拒单后旧仓唯一。',
        'summary.json分别统计成交与拒单、费用、实际重复及未知暴露；持久化指标保留代理切换。',
        str(risk_summary),'目标及成交后历史情景风险不保证未来或所有持有日风险。仓位变化不能解释为alpha增强。名称、复权、时点与幸存者偏差仍未认证。']
    for name in ['comparison','exposure','risk']: lines+=['',f'![{name}]({name}.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def _plots(out,accounts,decisions,risk):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        for ax in fig.axes: ax.legend(); ax.grid(alpha=.2)
        fig.suptitle('C1 / 5bp / nonblind unverified development'); fig.tight_layout()
        for ext in ['png','svg']: fig.savefig(out/f'{name}.{ext}')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for arm,a in accounts.items():
        ds=[date.fromisoformat(r['date']) for r in a['ledger']]; nav=np.array([float(r['nav'])/1e6 for r in a['ledger']])
        axes[0].plot(ds,nav,label=arm); axes[1].plot(ds,nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1,label=arm)
    axes[0].set_title('NAV'); axes[1].set_title('Drawdown'); save(fig,'comparison')
    fig,ax=plt.subplots(figsize=(10,4))
    for arm,a in accounts.items(): ax.plot([date.fromisoformat(r['date']) for r in a['ledger']],[float(r['actual_equity']) for r in a['ledger']],label=arm)
    ax.set_title('Equity exposure'); save(fig,'exposure')
    fig,axes=plt.subplots(1,2,figsize=(12,4)); axes[0].plot([date.fromisoformat(r['signal_date']) for r in decisions],[r['scale'] for r in decisions],label='G1 scale')
    for key in ['budget','target_cvar','actual_cvar']: axes[1].plot([date.fromisoformat(r['signal_date']) for r in risk],[r[key] for r in risk],label=key)
    save(fig,'risk')
