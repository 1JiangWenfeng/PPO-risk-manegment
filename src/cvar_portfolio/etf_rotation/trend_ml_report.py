"""ML-specific presentation using frozen shared source-validation helpers."""
from datetime import date
from pathlib import Path
import json
import warnings
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from ..etf.artifacts import read_json, atomic_json
from .trend_report import _load, _clean, classify_delta
from .risk_report import paired_intervals

SLOTS={'M0':'T0','M1':'T1'}
PAIRS=[('M0','B4'),('M1','M0'),('M1','B6')]


def _fees(account, frozen, returns):
    daily=dict.fromkeys(frozen['days'],0.)
    for fill in account['fills']:
        if fill['status']=='filled': daily[fill['date']]+=float(fill['fee'])
    previous=np.r_[float(frozen['initial_cash']),[float(r['nav']) for r in account['ledger']][:-1]]
    drag=np.array([daily[d] for d in frozen['days']])/previous
    return dict(total_fees=sum(daily.values()),net_compounded_return=float(np.prod(1+returns)-1),
                sum_daily_fee_drag=float(drag.sum()),sum_daily_before_fee_attribution=float(np.sum(returns+drag)))


def _ic(path):
    rows=[]
    for key,part in pl.read_parquet(path).partition_by('signal_date',as_dict=True).items():
        valid=part.filter(pl.col('label').is_not_null())
        x,y=valid['prediction'].to_numpy(),valid['label'].to_numpy()
        if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0:
            rows.append(dict(signal_date=key[0].isoformat(),rank_ic=float(spearmanr(x,y).statistic)))
    return dict(signals=len(rows),mean_rank_ic=float(np.mean([r['rank_ic'] for r in rows])) if rows else None,rows=rows)


def report(out,cfg,roots):
    out=Path(out)
    if cfg['arms']!=list(SLOTS) or cfg['execution_slots']!={v:k for k,v in SLOTS.items()}:
        raise ValueError('execution_mapping')
    if cfg['costs']!=['0.0005'] or cfg['bootstrap']!=dict(replicates=1000,block=20,seed=20261119):
        raise ValueError('fixed_cost_bootstrap')
    accounts={}; frozen={}; frames=[]; returns={}
    for name in [*SLOTS,'B4','B6']:
        legacy=name not in SLOTS
        root=Path(roots[name.lower()]) if legacy else out
        account,inputs,metrics=_load(root,SLOTS.get(name,name),cfg,legacy)
        accounts[name]=account; frozen[name]=inputs
        frames.append(metrics.with_columns(pl.lit(name+'__cost_0.0005').alias('account')))
        nav=np.asarray([float(row['nav']) for row in account['ledger']])
        if not np.isfinite(nav).all() or np.any(nav<=0): raise ValueError('invalid_nav')
        returns[name]=nav/np.r_[float(inputs['initial_cash']),nav[:-1]]-1
        for field in ['days','schedule','unit_step']:
            if inputs[field]!=frozen['M0'][field]: raise ValueError('paired_identity:'+field)
    comparisons=[]
    for candidate,reference in PAIRS:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='All-NaN slice encountered')
            interval=paired_intervals(returns[candidate],returns[reference],cfg['bootstrap'])
        kind='risk' if reference=='M0' else 'score'
        comparisons.append(dict(new=candidate,reference=reference,cost='0.0005',comparison=kind,
            classification=classify_delta(interval['delta_sharpe'],interval['delta_cvar'],kind),
            replicates=1000,**interval))
    decisions=read_json(out/'T1__cost_0.0005/decisions.json')
    risk=read_json(out/'T1__cost_0.0005/risk-audit.json')
    expected=[r['signal_date'] for r in frozen['M1']['schedule']]
    if len(expected)!=cfg['expected_signals'] or any([r['signal_date'] for r in records]!=expected for records in [decisions,risk]):
        raise ValueError('incomplete_risk_decisions')
    scales=np.asarray([r['scale'] for r in decisions])
    if not np.isfinite(scales).all() or np.any((scales<0)|(scales>1)): raise ValueError('invalid_scales')
    risk_summary=dict(signals=len(risk),target_violations=sum(r['target_violation'] for r in risk),
        actual_violations=sum(r['actual_violation'] for r in risk),triggers=int(np.sum(scales<1)),
        scale_quantiles=np.quantile(scales,[0,.25,.5,.75,1]).tolist(),
        max_actual_excess=max([0.]+[r['actual_cvar']-r['budget'] for r in risk]),
        max_target_excess=max([0.]+[r['target_cvar']-r['budget'] for r in risk]))
    selections=[]
    for a,b in PAIRS[:2]:
        def stocks(row): return sorted(c for c,w in row['target_weights'].items() if c!='511010.SH' and float(w)>0)
        details=[dict(date=x['date'],new=stocks(x),reference=stocks(y)) for x,y in zip(accounts[a]['ledger'],accounts[b]['ledger']) if stocks(x)!=stocks(y)]
        selections.append(dict(new=a,reference=b,differing_days=len(details),details=details))
    metrics=pl.concat(frames,how='diagonal_relaxed')
    summary=_clean(dict(mode='local_research_unverified',data_certified=False,promotion_allowed=False,
        execution_slots=cfg['execution_slots'],completed_fits=3,comparisons=comparisons,metrics=metrics.to_dicts(),
        risk=risk_summary,selection_differences=selections,
        fees={n:_fees(a,frozen[n],returns[n]) for n,a in accounts.items()},
        ic_descriptive=_ic(out/'training/forward-predictions.parquet')))
    metrics.write_parquet(out/'metrics.parquet')
    pl.DataFrame([{k:v for k,v in row.items() if not isinstance(v,list)} for row in comparisons]).write_csv(out/'comparison.csv')
    atomic_json(out/'paired-bootstrap.json',_clean(comparisons)); atomic_json(out/'summary.json',summary)
    _plots(out,accounts,decisions,risk)
    _markdown(out,cfg,summary)
    return summary


def _markdown(out,cfg,summary):
    lines=['# ETF十二特征LightGBM分层报告','','**已看开发期、非盲、本地数据未认证；不晋升。**','',
        'M0：12特征评分与总仓位；M1：M0与等比例CVaR。',
        'Execution slots: T0 -> M0; T1 -> M1. Root completed_fits=3.',
        '每边5bp，初始100万元；'+cfg['start']+'至'+cfg['end']+'。',
        '固定三次年度拟合，无搜索或2024后行情读取。风险降低不能解释为alpha增强。','',
        '固定顺序M0/B4、M1/M0、M1/B6；20日循环配对区块，1000次，种子20261119。区间仅描述性，不消除开发选择偏差。',
        '夏普差正值较好；CVaR差负值较好，以下区间单位为百分点。','',
        '|比较|结论|夏普差|95%区间|CVaR差百分点|95%区间百分点|','|---|---|---|---|---|---|']
    for r in summary['comparisons']:
        cv=[None if v is None else v*100 for v in r['cvar_ci95']]
        delta=None if r['delta_cvar'] is None else r['delta_cvar']*100
        lines.append(f"|{r['new']}/{r['reference']}|{r['classification']}|{r['delta_sharpe']}|{r['sharpe_ci95']}|{delta}|{cv}|")
    fields=['account','period','total_return','annualized_return','sharpe','cvar_loss','max_drawdown','mean_equity_exposure','mean_treasury_exposure','mean_cash_exposure','fees','annualized_turnover']
    lines+=['','全期/逐年指标（收益、风险、仓位为小数；费用为元）：','', '|'+ '|'.join(fields)+'|','|'+'|'.join(['---']*len(fields))+'|']
    lines+=['|'+'|'.join(str(row.get(k)) for k in fields)+'|' for row in summary['metrics']]
    for name in ['risk','fees','selection_differences','ic_descriptive']:
        lines+=['',name+': '+json.dumps(summary[name],ensure_ascii=False)]
    lines+=['','费用前归因是净日收益加同日费用/前日净值，不是独立零成本可交易路径。',
        '目标与成交后CVaR使用历史情景；实现收益CVaR为事后日收益尾部指标，两者不可混写。IC仅事后描述，不选参。',
        '名称、复权、时点及幸存者偏差未认证；风险约束不保证未来风险。']
    for name in ['comparison','exposure','risk']: lines+=['',f'![{name}]({name}.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def _plots(out, accounts, decisions, risk):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    for arm,a in accounts.items():
        days=[date.fromisoformat(r['date']) for r in a['ledger']]
        nav=np.array([float(r['nav'])/1e6 for r in a['ledger']])
        axes[0].plot(days,nav,label=arm.replace("T0","M0").replace("T1","M1"))
        axes[1].plot(days,nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1,label=arm.replace("T0","M0").replace("T1","M1"))
    axes[0].set_title('NAV'); axes[1].set_title('Drawdown')
    def save(fig,name):
        for ax in fig.axes: ax.legend(); ax.grid(alpha=.2)
        fig.suptitle('5bp / unverified nonblind development'); fig.tight_layout()
        for ext in ['png','svg']: fig.savefig(out/f'{name}.{ext}')
        plt.close(fig)
    save(fig,'comparison')
    fig,ax=plt.subplots(figsize=(10,4))
    for arm,a in accounts.items(): ax.plot([date.fromisoformat(r['date']) for r in a['ledger']],[float(r['actual_equity']) for r in a['ledger']],label=arm.replace("T0","M0").replace("T1","M1"))
    ax.set_title('Equity exposure'); save(fig,'exposure')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].plot([date.fromisoformat(r['signal_date']) for r in decisions],[r['scale'] for r in decisions],label='M1 scale')
    for key in ['budget','target_cvar','actual_cvar']:
        axes[1].plot([date.fromisoformat(r['signal_date']) for r in risk],[r[key] for r in risk],label=key)
    save(fig,'risk')
