"""Fixed, descriptive trend comparisons from completed persisted accounts only."""
from datetime import date
from decimal import Decimal
from pathlib import Path, PureWindowsPath
import json
import warnings
import numpy as np
import polars as pl
from ..etf.artifacts import read_json, atomic_json, sha256, contained
from .risk_report import paired_intervals

PAIRS = [('T0', 'B4'), ('T1', 'T0'), ('T1', 'B6')]


def classify_delta(delta_sharpe, delta_cvar, comparison):
    if comparison not in {'score', 'risk'}:
        raise ValueError('unknown_comparison')
    if not np.isfinite([delta_sharpe, delta_cvar]).all():
        return 'undefined'
    passed = (delta_sharpe > 0 and delta_cvar <= 0) if comparison == 'score' else (delta_cvar < 0 and delta_sharpe >= 0)
    if passed:
        return 'point_improvement'
    if (delta_sharpe > 0 and delta_cvar > 0) or (delta_sharpe < 0 and delta_cvar < 0):
        return 'tradeoff'
    return 'not_joint_improvement'


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _reference_outputs(root, outputs):
    """Normalize historical Windows/POSIX keys without accepting aliases."""
    normalized = {}
    for relative, expected in outputs.items():
        if not isinstance(relative, str):
            raise ValueError('reference_output_key')
        path = PureWindowsPath(relative)
        if not path.parts or path.root or path.drive or '..' in path.parts:
            raise ValueError('reference_output_key:'+relative)
        contained(root, relative)
        key = path.as_posix()
        if key in normalized:
            raise ValueError('reference_output_duplicate:'+key)
        normalized[key] = expected
    return normalized


def _load(root, arm, cfg, legacy):
    dest = root / (arm+'__cost_0.0005')
    if legacy:
        manifest = read_json(root/'manifest.json')
        if manifest['status'] != 'completed':
            raise ValueError('reference_incomplete')
        binding = cfg['sources'][arm.lower()]['manifest_sha256']
        if sha256(root/'manifest.json') != binding:
            raise ValueError('manifest_changed')
        outputs = _reference_outputs(root, manifest['outputs'])
        for name in ['account.json', 'metrics.parquet', 'audit-inputs.json']:
            rel = dest.name+'/'+name
            if outputs.get(rel) != sha256(dest/name):
                raise ValueError('reference_output_changed:'+rel)
    else:
        state = read_json(dest/'status.json')
        if state['status'] != 'completed' or state['account_id'] != dest.name or state['arm'] != arm:
            raise ValueError('account_incomplete_or_identity')
    account = read_json(dest/'account.json')
    frozen = read_json(dest/'audit-inputs.json')
    if account['failure'] or Decimal(frozen['cost']) != Decimal('0.0005') or Decimal(frozen['initial_cash']) != Decimal('1000000'):
        raise ValueError('account_cost_initial_or_failure')
    days = [r['date'] for r in account['ledger']]
    if days != sorted(set(days)) or days != frozen['days'] or len(days) != cfg['expected_days'] or days[0] != cfg['start'] or days[-1] != cfg['end']:
        raise ValueError('account_dates')
    metrics = pl.read_parquet(dest/'metrics.parquet')
    periods = ['all'] + sorted({d[:4] for d in days})
    if sorted(metrics['period'].to_list()) != sorted(periods) or any(r['status'] != 'complete' or r['days'] != (len(days) if r['period']=='all' else sum(d.startswith(r['period']) for d in days)) for r in metrics.to_dicts()):
        raise ValueError('incomplete_metrics')
    return account, frozen, metrics.with_columns(pl.lit(dest.name).alias('account'))


def _report_slots(out: Path, cfg: dict, roots: dict[str, Path]) -> dict:
    """Write preseal report; root completion is intentionally not required."""
    out = Path(out)
    if cfg['arms'] != ['T0', 'T1'] or cfg['costs'] != ['0.0005']:
        raise ValueError('fixed_arms_cost')
    if cfg['bootstrap'] != dict(replicates=1000, block=20, seed=20261119):
        raise ValueError('fixed_bootstrap')
    accounts, frozen, metrics, returns = {}, {}, [], {}
    for arm in ['T0', 'T1', 'B4', 'B6']:
        root = Path(roots[arm.lower()]) if arm in {'B4', 'B6'} else out
        a, f, m = _load(root, arm, cfg, arm in {'B4', 'B6'})
        accounts[arm], frozen[arm] = a, f
        metrics.append(m)
        nav = np.array([float(r['nav']) for r in a['ledger']])
        if not np.isfinite(nav).all() or np.any(nav <= 0):
            raise ValueError('invalid_nav')
        returns[arm] = nav/np.r_[float(f['initial_cash']), nav[:-1]]-1
    for arm in accounts:
        for key in ['days', 'schedule', 'unit_step']:
            if frozen[arm][key] != frozen['T0'][key]:
                raise ValueError('paired_identity:'+key)
    full = pl.concat(metrics, how='diagonal_relaxed')
    comparisons = []
    for a, b in PAIRS:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            interval = paired_intervals(returns[a], returns[b], cfg['bootstrap'])
        kind = 'risk' if (a,b)==('T1','T0') else 'score'
        comparisons.append(dict(new=a, reference=b, cost='0.0005', comparison=kind,
            classification=classify_delta(interval['delta_sharpe'], interval['delta_cvar'], kind),
            replicates=cfg['bootstrap']['replicates'], **interval))
    decisions = read_json(out/'T1__cost_0.0005/decisions.json')
    risk = read_json(out/'T1__cost_0.0005/risk-audit.json')
    signals = [r['signal_date'] for r in frozen['T1']['schedule']]
    if (len(signals) != cfg['expected_signals'] or
        [r['signal_date'] for r in decisions] != signals or
        [r['signal_date'] for r in risk] != signals):
        raise ValueError('incomplete_risk_decisions')
    scales = [float(d['scale']) for d in decisions]
    if not np.isfinite(scales).all() or any(s < 0 or s > 1 for s in scales):
        raise ValueError('invalid_scales')
    risk_summary = dict(signals=len(risk), target_violations=sum(r['target_violation'] for r in risk),
        actual_violations=sum(r['actual_violation'] for r in risk),
        triggers=sum(s < 1 for s in scales), scale_quantiles=np.quantile(scales,[0,.25,.5,.75,1]).tolist() if scales else [],
        max_actual_excess=max([0.]+[r['actual_cvar']-r['budget'] for r in risk]),
        max_target_excess=max([0.]+[r['target_cvar']-r['budget'] for r in risk]))
    selection = []
    for arm in ['T0','T1']:
        ref = 'B4' if arm=='T0' else 'T0'
        diff = []
        for x,y in zip(accounts[arm]['ledger'], accounts[ref]['ledger']):
            codes = lambda r: sorted(c for c,w in r['target_weights'].items() if c!='511010.SH' and float(w)>0)
            if codes(x) != codes(y):
                diff.append(dict(date=x['date'], new=codes(x), reference=codes(y)))
        selection.append(dict(new=arm,reference=ref,differing_days=len(diff),details=diff))
    fees = {}
    for arm,a in accounts.items():
        nav = np.array([float(r['nav']) for r in a['ledger']]); prev=np.r_[1e6,nav[:-1]]
        day_fees = {d:0. for d in frozen[arm]['days']}
        for f in a['fills']:
            if f['status']=='filled': day_fees[f['date']] += float(f['fee'])
        drag=np.array(list(day_fees.values()))/prev
        fees[arm]=dict(total_fees=sum(day_fees.values()), net_compounded_return=float(np.prod(1+returns[arm])-1),
            sum_daily_fee_drag=float(drag.sum()), sum_daily_before_fee_attribution=float((returns[arm]+drag).sum()))
    summary = dict(mode='local_research_unverified',data_certified=False,promotion_allowed=False,
        comparisons=comparisons,metrics=full.to_dicts(),risk=risk_summary,selection_differences=selection,fees=fees)
    full.write_parquet(out/'metrics.parquet')
    pl.DataFrame([{k:v for k,v in r.items() if not isinstance(v,list)} for r in comparisons]).write_csv(out/'comparison.csv')
    atomic_json(out/'paired-bootstrap.json',_clean(comparisons))
    atomic_json(out/'summary.json',_clean(summary))
    _plots(out, accounts, decisions, risk)
    lines=['# ETF十二特征LightGBM分层报告', '', '**已看开发期、非盲、本地数据未认证；不晋升。**', '',
        '固定比较顺序：T0/B4评分变化、T1/T0风险增量、T1/B6综合效果；综合结果不覆盖前两项。',
        '每边5bp，初始全现金100万元；'+cfg['start']+'至'+cfg['end']+'。', '',
        '夏普差为正较好；CVaR差为负较好。CVaR差×100为百分点，水平×100为百分数。',
        '20日循环配对区块、1000次、种子20261119；区间是描述性不确定性。点估计改善不等于稳定有效。', '',
        '|比较|结论|夏普差及95%区间|CVaR差（百分点）及95%区间|有限夏普重抽样数|', '|---|---|---|---|---|']
    for r in comparisons:
        lines.append(f'|{r["new"]}/{r["reference"]}|{r["classification"]}|{r["delta_sharpe"]:.4f} {r["sharpe_ci95"]}|{r["delta_cvar"]*100:.4f} {np.array(r["cvar_ci95"])*100}|{r["finite_sharpe_replicates"]}/{r["replicates"]}|')
    lines += ['', '全期与逐年完整指标、仓位、费用和双边换手见 metrics.parquet：', '', '|账户|期间|净收益|年化净收益|夏普|CVaR95|回撤|股票|国债|现金|费用元|年化换手|', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in full.to_dicts():
        def fmt(key, pct=False):
            v=r.get(key)
            return 'undefined' if v is None or not np.isfinite(v) else (f'{v:.3%}' if pct else f'{v:.4f}')
        keys=['total_return','annualized_return','sharpe','cvar_loss','max_drawdown','mean_equity_exposure','mean_treasury_exposure','mean_cash_exposure','fees','annualized_turnover']
        lines.append('|'+r['account']+'|'+r['period']+'|'+'|'.join(fmt(k,k not in {'sharpe','fees','annualized_turnover'}) for k in keys)+'|')
    lines += ['', 'T1触发与s分布、目标及成交后风险超限：',json.dumps(_clean(risk_summary),ensure_ascii=False), '',
        '选券差异为每日股票目标代码集合差异（T0/B4、T1/T0），含冻结目标持续日，详见summary.json。',
        '费用归因采用同日费用/前日净值，净日收益加该项仅是持仓路径的费用前算术归因；不是独立零成本可交易路径，也不是净累计收益简单加总费用。详见summary.json。',
        '目标及成交后风险仅为调仓时历史情景CVaR，不保证未来或全部持有日风险；仓位差异不能解释为alpha增强。',
        '名称、复权、时点及幸存者偏差未认证；后验开发选择偏差未被区间消除。固定三次年度拟合；无搜索或2024后价格读取。']
    for name in ['comparison','exposure','risk']: lines += ['',f'![{name}]({name}.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return _clean(summary)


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


def report(out, cfg, roots):
    if cfg['execution_slots'] != {'T0':'M0','T1':'M1'} or cfg['arms'] != ['M0','M1']:
        raise ValueError('execution_mapping')
    result = _report_slots(Path(out), dict(cfg, arms=['T0','T1']), roots)
    def relabel(value):
        if isinstance(value, dict): return {relabel(k):relabel(v) for k,v in value.items()}
        if isinstance(value, list): return [relabel(v) for v in value]
        if isinstance(value, str): return value.replace('T0','M0').replace('T1','M1')
        return value
    result = relabel(result)
    result['execution_slots'] = cfg['execution_slots']
    predictions = pl.read_parquet(Path(out)/'training/forward-predictions.parquet')
    from scipy.stats import spearmanr
    ic=[]
    for key, part in predictions.partition_by('signal_date', as_dict=True).items():
        valid=part.filter(pl.col('label').is_not_null())
        x,y=valid['prediction'].to_numpy(),valid['label'].to_numpy()
        if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0:
            ic.append(dict(signal_date=key[0].isoformat(),rank_ic=float(spearmanr(x,y).statistic)))
    result['ic_descriptive'] = dict(signals=len(ic), mean_rank_ic=float(np.mean([r['rank_ic'] for r in ic])) if ic else None, rows=ic)
    for name in ['summary.json','paired-bootstrap.json']:
        atomic_json(Path(out)/name, result if name=='summary.json' else relabel(read_json(Path(out)/name)))
    for name in ['comparison.csv','report.md']:
        path=Path(out)/name; path.write_text(relabel(path.read_text(encoding='utf-8')),encoding='utf-8')
    table=pl.read_parquet(Path(out)/'metrics.parquet').with_columns(pl.col('account').str.replace_all('T0','M0').str.replace_all('T1','M1'))
    table.write_parquet(Path(out)/'metrics.parquet')
    with (Path(out)/'report.md').open('a',encoding='utf-8') as f:
        f.write('\nExecution slots: T0 -> M0; T1 -> M1. Root completed_fits=3.\n')
        f.write('Descriptive IC, never selection: '+json.dumps(result['ic_descriptive'],ensure_ascii=False)+'\n')
    return result
