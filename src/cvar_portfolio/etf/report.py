"""Auditable ETF reports from immutable completed account artifacts.

This is a reporting boundary, not a training, selection or promotion API.
Every read is bound by the verified manifest closure. Every statistic is
recomputed from continuous accounts, including the first return of each year.
"""
from collections import defaultdict
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from .config import research_semantics, validate_implemented_semantics
import re

import numpy as np
import polars as pl

from .artifacts import atomic_json, contained, read_json, sha256, validate_manifest
from .contracts import FEATURE_NAMES, InvalidData
from .metrics import daily_net_returns, direction, summarize_returns
from .statistics import paired_intervals


STRATEGIES = tuple(f'{m}_{r}' for m in ('huber', 'mse', 'lambdarank')
                   for r in ('raw', 'buffered')) + ('all_pool', 'momentum20')
COSTS = (.0005, .001)


def _bound_files(root, manifest):
    files = set(manifest['outputs'])
    for path in manifest.get('dependencies', {}):
        files.update(_bound_files(root, read_json(contained(root, path))))
    return files


def _number(value):
    try:
        result = D(str(value))
        if not result.is_finite(): raise ValueError('nonfinite')
        return result
    except Exception as exc:
        raise InvalidData('account amounts must be finite decimals') from exc


def _equal(left, right, label):
    if abs(_number(left)-_number(right)) > D('0.00000001'):
        raise InvalidData(f'account reconciliation failed: {label}')


def _dates(values):
    try:
        dates = [date.fromisoformat(str(v)) for v in values]
    except (ValueError, TypeError) as exc:
        raise InvalidData('invalid report calendar') from exc
    if not dates or dates != sorted(set(dates)):
        raise InvalidData('report calendar must be nonempty, unique, sorted')
    return dates


def _validate_periods(inputs, config):
    market = _dates(inputs['market_calendar'])
    periods = inputs['periods']
    if not periods or set(periods)-{'development', 'final'}:
        raise InvalidData('unknown or empty account period')
    final_start = date.fromisoformat(config['calendar']['final_start'])
    final_end = date.fromisoformat(config['calendar']['final_end'])
    for period, values in periods.items():
        dates = _dates(values)
        if dates != [d for d in market if dates[0] <= d <= dates[-1]]:
            raise InvalidData('period omits an independent market calendar date')
        if dates[-1] > final_end or (period=='development' and dates[-1]>=final_start) or (period=='final' and dates[0]<final_start):
            raise InvalidData('account period violates development/final boundary')
        if not inputs.get('technical_smoke'):
            start = date(min(config['calendar']['development_years']), 1, 1) if period=='development' else final_start
            end = date(max(config['calendar']['development_years']), 12, 31) if period=='development' else final_end
            if dates != [d for d in market if start<=d<=end]:
                raise InvalidData('real report omits protocol evaluation dates')
    expected = {(p, s, c, f'{p}/{s}_{int(c*10000)}bp') for p in periods for s in STRATEGIES for c in COSTS}
    specs = inputs['expected_accounts']
    actual = {(s['period'], s['strategy'], s['cost'], s['account_id']) for s in specs}
    if actual!=expected or len(specs)!=len(expected):
        raise InvalidData('expected account contract must contain all 16 branches per period')
    return periods, specs


def _reconstruct(accounts, events, panel, specs, periods, initial_nav):
    expected_ids = {s['account_id'] for s in specs}
    if set(accounts['account_id'].unique()) != expected_ids:
        actual_ids = set(accounts['account_id'].unique())
        raise InvalidData(f'missing account branches: {sorted(expected_ids-actual_ids)}; unexpected: {sorted(actual_ids-expected_ids)}')
    raw = {}
    for r in panel.select('trade_date', 'ts_code', 'close').iter_rows(named=True):
        key = (str(r['trade_date']), r['ts_code'])
        if key in raw: raise InvalidData('duplicate raw price')
        value = r['close']
        raw[key] = _number(value) if value is not None and np.isfinite(value) else None
    positions, fills = defaultdict(list), defaultdict(list)
    valid_days = {(s['account_id'], day) for s in specs for day in periods[s['period']]}
    for name, target in (('positions', positions), ('fills', fills)):
        for row in events[name]:
            key = (row['account_id'], row['date'])
            if key not in valid_days: raise InvalidData('event outside account evaluation calendar')
            target[key].append(row)
    daily = []
    for spec in specs:
        rows = accounts.filter(pl.col('account_id')==spec['account_id']).sort('date').to_dicts()
        if [r['date'] for r in rows] != periods[spec['period']]:
            raise InvalidData('incomplete or duplicate account dates')
        navs = [float(_number(r['nav'])) for r in rows]
        returns = daily_net_returns(initial_nav, navs)
        previous = _number(initial_nav)
        peak = float(initial_nav)
        for row, ret in zip(rows, returns):
            if (row['period'],row['strategy'],row['cost']) != (spec['period'],spec['strategy'],spec['cost']):
                raise InvalidData('account identity does not match expected branch')
            key = (spec['account_id'], row['date'])
            equity, seen = D('0'), set()
            for pos in positions[key]:
                code = pos['ts_code']; price = raw.get((row['date'], code))
                if code in seen or price is None or price<=0: raise InvalidData('duplicate position or missing raw mark')
                seen.add(code)
                _equal(pos['price'], price, 'position raw price')
                equity += _number(pos['quantity'])*price
            fee, notional, rejected = D('0'), D('0'), 0
            for fill in fills[key]:
                if fill['status']=='filled':
                    price = raw.get((row['date'], fill['ts_code']))
                    if price is None or price<=0: raise InvalidData('fill raw price missing')
                    _equal(fill['price'], price, 'fill raw price')
                    amount = _number(fill['quantity'])*price
                    _equal(fill['notional'], amount, 'fill notional')
                    _equal(fill['fee'], amount*_number(spec['cost']), 'fill fee')
                else:
                    rejected += 1
                    _equal(fill['fee'], 0, 'rejected fee')
                    _equal(fill['notional'], 0, 'rejected notional')
                fee += _number(fill['fee']); notional += _number(fill['notional'])
            _equal(row['fee'], fee, 'daily fee')
            _equal(row['notional'], notional, 'daily notional')
            if row['rejected'] != rejected: raise InvalidData('rejected order count mismatch')
            nav, cash, receivables = (_number(row[k]) for k in ('nav','cash','receivables'))
            _equal(nav, cash+equity+receivables, 'NAV decomposition')
            if not np.isclose(float(row['net_return']), ret, atol=1e-12, rtol=1e-10):
                raise InvalidData('stored return disagrees with continuous NAV')
            peak = max(peak, float(nav))
            daily.append(dict(account_id=spec['account_id'],period=spec['period'],strategy=spec['strategy'],
                cost=spec['cost'], date=row['date'], nav=float(nav), previous_nav=float(previous),
                net_return=float(ret), normalized_nav=float(nav)/initial_nav,
                drawdown=float(nav)/peak-1, cash=float(cash), equity=float(equity), receivables=float(receivables),
                equity_exposure=float(equity/nav) if nav>0 else None,
                cash_exposure=float(cash/nav) if nav>0 else None,
                receivables_exposure=float(receivables/nav) if nav>0 else None,
                fee=float(fee), notional=float(notional), turnover=float(notional/previous),
                fee_over_previous_nav=float(fee/previous), rejected=rejected))
            previous = nav
    return pl.DataFrame(daily)


def _coverage(coverage, candidates, periods):
    rows, candidate_rows, factors = [], [], []
    lookup = defaultdict(list)
    for row in candidates['rows']:
        lookup[(row['period'],row['signal_date'])].append(row)
    for period, dates in periods.items():
        for stamp in dates:
            data = coverage.filter(pl.col('signal_date')==date.fromisoformat(stamp))
            if not data.height or data['ts_code'].n_unique()!=data.height:
                raise InvalidData('missing or duplicate daily factor coverage')
            if any(data[k].null_count() for k in ('in_u','in_s','in_c','finite_feature_count')):
                raise InvalidData('incomplete coverage flags')
            if data.filter((pl.col('in_c') & ~pl.col('in_s')) | (pl.col('in_s') & ~pl.col('in_u'))).height:
                raise InvalidData('coverage C/S/U nesting invalid')
            u = data.filter(pl.col('in_u')); s = data.filter(pl.col('in_s')); c = data.filter(pl.col('in_c'))
            rows.append(dict(period=period,date=stamp, audit_rows=data.height,u_count=u.height,s_count=s.height,
                c_count=c.height, s_over_u=s.height/u.height if u.height else None,
                c_over_u=c.height/u.height if u.height else None,
                mean_finite_features=u['finite_feature_count'].mean() if u.height else None))
            for factor in FEATURE_NAMES:
                if factor not in u.columns:
                    raise InvalidData(f'missing raw factor coverage column: {factor}')
                finite = u.select((pl.col(factor).is_not_null() & pl.col(factor).is_finite()).sum()).item()
                factors.append(dict(period=period,date=stamp,factor=factor,u_count=u.height,
                    finite_count=finite,coverage=finite/u.height if u.height else None))
            daily = lookup[(period,stamp)]
            if len(daily)!=8 or {r['strategy'] for r in daily}!=set(STRATEGIES):
                raise InvalidData('incomplete candidate strategy coverage')
            candidate_rows.extend(dict(period=period,date=stamp,strategy=r['strategy'],valid=r['valid'],
                rebalance=r['rebalance'],reason=r.get('reason')) for r in daily)
    return pl.DataFrame(rows), pl.DataFrame(candidate_rows), pl.DataFrame(factors)


def _cached_metrics_check(summary, cached):
    """Cached values are diagnostics only: mismatches never replace account math."""
    lookup = {r['account_id']:r for r in cached.get('metrics',[])}
    checks = []
    for row in summary.filter(pl.col('segment').is_in(['development','final']) & (pl.col('status')!='not_run')).iter_rows(named=True):
        for metric in ('sharpe','cvar_loss','annualized_return','max_drawdown'):
            old = lookup.get(row['account_id'],{})
            value = old.get(metric)
            new = row[metric]
            match = value is None and new is None
            if value is not None and new is not None:
                match = np.isclose(float(value),new,rtol=1e-10,atol=1e-12)
            checks.append(dict(account_id=row['account_id'],metric=metric,recomputed=new,cached=value,
                status='missing_cached_value' if metric not in old else 'match' if match else 'mismatch'))
    return pl.DataFrame(checks,infer_schema_length=None)


def _segments(periods, config):
    segments = [('development','development',periods.get('development',[]))]
    segments += [(f'development_{year}','development',[d for d in periods.get('development',[]) if d[:4]==str(year)])
                 for year in config['calendar']['development_years']]
    segments.append(('final','final',periods.get('final',[])))
    if 'final' in periods:
        segments += [(f'final_{year}','final',[d for d in periods['final'] if d[:4]==year])
                     for year in sorted({d[:4] for d in periods['final']})]
    return segments


def _comparison_pairs(period):
    pairs = []
    for cost in COSTS:
        suffix = f'_{int(cost*10000)}bp'
        for candidate in STRATEGIES[:6]:
            pairs.extend((f'{period}/{candidate}{suffix}',f'{period}/{benchmark}{suffix}')
                         for benchmark in ('all_pool','momentum20'))
        pairs.extend((f'{period}/{model}_buffered{suffix}',f'{period}/{model}_raw{suffix}')
                     for model in ('huber','mse','lambdarank'))
    return pairs


def _tables(daily, periods, config, synthetic):
    summary, intervals, cross_cost, availability = [], [], [], []
    settings = config.get('proposed',{}).get('statistics_rules',{}).get('values',{})
    for segment, period, dates in _segments(periods,config):
        availability.append(dict(segment=segment,period=period,n_days=len(dates),
                                 status='available' if dates else 'not_run',nonblind=period=='final'))
        for strategy in STRATEGIES:
            for cost in COSTS:
                account_id = f'{period}/{strategy}_{int(cost*10000)}bp'
                base = dict(segment=segment,period=period,account_id=account_id,strategy=strategy,cost=cost,
                            n_days=len(dates),nonblind=period=='final',input_kind='synthetic' if synthetic else 'real')
                if not dates:
                    summary.append(dict(base,status='not_run',reason='evaluation segment was not executed'))
                    continue
                data = daily.filter((pl.col('account_id')==account_id) & pl.col('date').is_in(dates)).sort('date')
                values = data['net_return'].to_numpy()
                metrics = summarize_returns(values,float(data['previous_nav'][0]))
                status = ('insufficient_sample' if len(dates)<settings.get('minimum_days',200) else
                          'degenerate_sharpe' if metrics['sharpe'] is None else 'available')
                summary.append(dict(base,**metrics,status=status,reason=None,tail_weight=.05*len(dates),
                    cumulative_return=float(data['nav'][-1]/data['previous_nav'][0]-1),
                    total_fee=data['fee'].sum(),total_notional=data['notional'].sum(),
                    total_turnover=data['turnover'].sum(),sum_fee_over_previous_nav=data['fee_over_previous_nav'].sum(),
                    mean_equity_exposure=data['equity_exposure'].mean(),mean_cash_exposure=data['cash_exposure'].mean(),
                    mean_receivables_exposure=data['receivables_exposure'].mean(),rejected=data['rejected'].sum()))
        if not dates: continue
        data = daily.filter((pl.col('period')==period) & pl.col('date').is_in(dates))
        wide = data.select('date','account_id','net_return').pivot(on='account_id',index='date',values='net_return').sort('date')
        stats = paired_intervals(wide,_comparison_pairs(period),{**config,'expected_dates':dates,'period':segment})
        intervals.append(stats.with_columns(pl.lit(synthetic).alias('technical_only'),pl.lit(period=='final').alias('nonblind')))
        main = stats.filter(pl.col('block_role')=='main').to_dicts()
        grouped = defaultdict(dict)
        for row in main:
            candidate = row['candidate'].rsplit('_',1)[0]; benchmark = row['benchmark'].rsplit('_',1)[0]
            grouped[(candidate,benchmark)].setdefault(row['candidate'].rsplit('_',1)[1],{})[row['metric']] = row
        for (candidate,benchmark), costs in grouped.items():
            labels, reliable = {}, True
            for cost in ('5bp','10bp'):
                pair = costs[cost]
                labels[cost] = direction(pair['sharpe']['observed'],pair['cvar_loss']['observed'],
                                        settings.get('sharpe_tolerance',1e-8),settings.get('cvar_tolerance',1e-10))
                reliable &= all(r['status']=='formal' for r in pair.values())
            both = all(v=='improved' for v in labels.values())
            cross_cost.append(dict(segment=segment,candidate=candidate,benchmark=benchmark,
                direction_5bp=labels['5bp'],direction_10bp=labels['10bp'],both_costs_point_improved=both,
                status='technical_only' if synthetic else 'available' if reliable else 'insufficient_or_unreliable',
                supported_cross_cost_improvement=both and reliable and not synthetic))
    return (pl.DataFrame(summary,infer_schema_length=None),pl.concat(intervals),
            pl.DataFrame(cross_cost),pl.DataFrame(availability))


def _charts(out, daily, summary, coverage, synthetic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    caption = 'SYNTHETIC TECHNICAL DIAGNOSTIC - no financial conclusion' if synthetic else 'RESEARCH PROXY - final period NONBLIND - no model promotion'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    periods = daily['period'].unique(maintain_order=True).to_list()
    sample_labels = []
    for period in periods:
        data = summary.filter(pl.col('segment')==period)
        statuses = ', '.join(sorted(set(data['status'].to_list())))
        sample_labels.append(f"{period}: n={data['n_days'][0]} ({statuses})")
    caption += '\n' + '; '.join(sample_labels)
    colors = {name:plt.get_cmap('tab10')(i) for i,name in enumerate(STRATEGIES)}
    def finish(fig, name, title):
        fig.suptitle(title+'\n'+caption,fontsize=12)
        fig.tight_layout(rect=(0,.02,1,.90))
        fig.savefig(out/(name+'.png'),dpi=130,metadata={'Software':'ETF audit report'})
        plt.close(fig)
    fig, axes = plt.subplots(2,len(periods),figsize=(14*len(periods),8),squeeze=False)
    for col,period in enumerate(periods):
        for strategy in STRATEGIES:
            for cost in COSTS:
                d = daily.filter((pl.col('period')==period)&(pl.col('strategy')==strategy)&(pl.col('cost')==cost))
                x=[date.fromisoformat(v) for v in d['date']]
                label=f'{strategy} {int(cost*10000)}bp'
                for row,field in enumerate(('normalized_nav','drawdown')):
                    axes[row,col].plot(x,d[field],color=colors[strategy],ls='-' if cost==COSTS[0] else '--',label=label)
                    axes[row,col].set_title(period+' / '+field); axes[row,col].grid(alpha=.2)
        axes[0,col].legend(ncol=2,fontsize=7)
    finish(fig,'nav_drawdown','Continuous accounts: NAV and drawdown')
    fig,axes=plt.subplots(len(periods),2,figsize=(14,8*len(periods)),squeeze=False)
    for row,period in enumerate(periods):
        records=summary.filter(pl.col('segment')==period).to_dicts()
        labels=[f"{r['strategy']} {int(r['cost']*10000)}bp" for r in records]
        for col,metric in enumerate(('sharpe','cvar_loss')):
            for i,r in enumerate(records):
                if r[metric] is None:
                    axes[row,col].text(0,i,'undefined',va='center',fontsize=8)
                else:
                    axes[row,col].barh(i,r[metric],color=colors[r['strategy']],hatch='//' if r['cost']==COSTS[1] else '')
            axes[row,col].set_yticks(range(len(records)),labels)
            axes[row,col].invert_yaxis()
            axes[row,col].set(xlabel='Annualized Sharpe' if metric=='sharpe' else 'Daily loss CVaR95 (decimal)',title=period)
            axes[row,col].axvline(0,color='black',lw=.7);axes[row,col].grid(axis='x',alpha=.2)
    finish(fig,'sharpe_cvar','Risk and return: aligned branch point estimates')
    fig,axes=plt.subplots(2,len(periods),figsize=(14*len(periods),8),squeeze=False)
    for col,period in enumerate(periods):
        for strategy in STRATEGIES:
            for cost in COSTS:
                d=daily.filter((pl.col('period')==period)&(pl.col('strategy')==strategy)&(pl.col('cost')==cost))
                for row,field in enumerate(('equity_exposure','cash_exposure')):
                    axes[row,col].plot([date.fromisoformat(v) for v in d['date']],d[field],color=colors[strategy],ls='-' if cost==COSTS[0] else '--',label=f'{strategy} {int(cost*10000)}bp')
                    axes[row,col].set_title(period+' / '+field);axes[row,col].grid(alpha=.2)
        axes[0,col].legend(ncol=2,fontsize=7)
    finish(fig,'exposures','Actual equity and cash / NAV (receivables separately in CSV)')
    fig,axes=plt.subplots(1,len(periods),figsize=(13*len(periods),6),squeeze=False)
    cost_rows=[]
    for col,period in enumerate(periods):
        for i,strategy in enumerate(STRATEGIES):
            d=summary.filter((pl.col('segment')==period)&(pl.col('strategy')==strategy)).sort('cost').to_dicts()
            delta=d[1]['cumulative_return']-d[0]['cumulative_return']
            cost_rows.append(dict(period=period,strategy=strategy,return_10bp_minus_5bp=delta,
                                  fee_5bp=d[0]['total_fee'],fee_10bp=d[1]['total_fee']))
            axes[0,col].bar(i,delta,color=colors[strategy])
        axes[0,col].set_xticks(range(8),STRATEGIES,rotation=35,ha='right')
        axes[0,col].set(title=period,ylabel='Cumulative net return: 10bp minus 5bp');axes[0,col].axhline(0,c='black',lw=.7)
    finish(fig,'cost_difference','Cost sensitivity (includes cost-induced execution differences)')
    pl.DataFrame(cost_rows).write_csv(out/'cost_difference.csv')
    annual=summary.filter(pl.col('segment').str.contains(r'_(20\d\d)$') & (pl.col('status')!='not_run'))
    fig,ax=plt.subplots(figsize=(15,7))
    segments=annual['segment'].unique(maintain_order=True).to_list()
    for i,segment in enumerate(segments):
        d=annual.filter(pl.col('segment')==segment)
        for j,(strategy,cost) in enumerate((s,c) for s in STRATEGIES for c in COSTS):
            r=d.filter((pl.col('strategy')==strategy)&(pl.col('cost')==cost)).row(0,named=True)
            ax.bar(i+(j-7.5)*.045,r['cumulative_return'],width=.043,color=colors[strategy],hatch='//' if cost==COSTS[1] else '',label=f'{strategy} {int(cost*10000)}bp' if i==0 else None)
    ax.set_xticks(range(len(segments)),segments);ax.set_ylabel('Cumulative net return within available year dates')
    ax.legend(ncol=4,fontsize=7);ax.axhline(0,c='black',lw=.7)
    finish(fig,'annual_performance','Annual performance (continuous first return; unavailable years omitted)')
    fig,axes=plt.subplots(1,len(periods),figsize=(12*len(periods),5),squeeze=False)
    for col,period in enumerate(periods):
        d=coverage.filter(pl.col('period')==period)
        for field in ('u_count','s_count','c_count'):
            axes[0,col].plot([date.fromisoformat(v) for v in d['date']],d[field],label=field)
        axes[0,col].set(title=period,ylabel='ETF count');axes[0,col].legend();axes[0,col].grid(alpha=.2)
    finish(fig,'data_coverage','Explicit eligibility U, scoreable S and common C flags')


def build_report(run_root: Path, manifest: dict) -> Path:
    """Write only runtime.output_root; return Markdown, never change upstream."""
    root = Path(run_root).resolve()
    validate_manifest(root,manifest)
    if manifest.get('stage') != 'backtest':
        raise InvalidData('report requires a completed backtest manifest')
    runtime = manifest.get('runtime',{})
    out = Path(runtime.get('output_root','')).resolve()
    files = _bound_files(root,manifest)
    if out==root or not out.is_relative_to(root) or any(contained(root,p).is_relative_to(out) for p in files):
        raise InvalidData('report output must be a separate directory inside run root')
    if out.exists() and any(out.iterdir()):
        raise InvalidData('report output already contains files; preserve previous attempt')
    out.mkdir(parents=True,exist_ok=True)
    def bound(name):
        if name not in files: raise InvalidData(f'report input not bound by manifest: {name}')
        return contained(root,name)
    try:
        inputs = read_json(bound(runtime['report_inputs']))
        config = runtime['protocol']
        validate_implemented_semantics(config)
        if research_semantics(manifest.get('business',{}).get('config',config),'report') != research_semantics(config,'report'):
            raise InvalidData('report protocol differs from upstream business identity')
        if inputs['initial_nav'] != config['portfolio']['initial_cash']:
            raise InvalidData('initial NAV differs from frozen account protocol')
        periods,specs = _validate_periods(inputs,config)
        events = read_json(bound(inputs['events']))
        if inputs.get('failed_branches') or events.get('failures'):
            raise InvalidData(f"failed account branches: {inputs.get('failed_branches',[])} {events.get('failures',[])}")
        accounts=pl.read_parquet(bound(inputs['accounts']))
        panel=pl.read_parquet(bound(inputs['panel']))
        daily=_reconstruct(accounts,events,panel,specs,periods,float(inputs['initial_nav']))
        coverage,candidates,factors=_coverage(pl.read_parquet(bound(inputs['coverage'])),read_json(bound(inputs['candidates'])),periods)
        synthetic=inputs.get('input_kind')=='synthetic'
        summary,intervals,cross,availability=_tables(daily,periods,config,synthetic)
        metrics_path=(Path(inputs['accounts']).parent/'metrics.json').as_posix()
        cached=read_json(bound(metrics_path))
        checks=_cached_metrics_check(summary,cached)
        for name,frame in dict(daily=daily,summary=summary,intervals=intervals,cross_cost=cross,
                               coverage=coverage,candidate_coverage=candidates,factor_coverage=factors,
                               cached_metrics_check=checks,segments=availability).items():
            frame.write_csv(out/(name+'.csv'))
        atomic_json(out/'execution-diagnostics.json',dict(diagnostics=events.get('diagnostics',[]),
            rejected_fills=[r for r in events['fills'] if r['status']!='filled'],failures=events.get('failures',[])))
        _charts(out,daily,summary,coverage,synthetic)
        text = '# ETF 年度排序研究审计报告\n\n'
        text += ('**合成技术验收，不是正式金融效果。**\n\n' if synthetic else '**研究代理结果，不代表真实交易或模型晋升。**\n\n')
        text += ('最终期 2024—2026 非盲，仅冻结评分；未执行区间在 segments.csv 和 summary.csv 标记 not_run。'
                 '开发与最终为独立资金生命周期；各年从连续账户原始日收益重算，不平均年度 Sharpe。\n\n')
        text += f"范围：{inputs.get('scope','未提供')}。本次 {len(specs)} 个账户、{daily.height} 个账户日。\n\n"
        filled_count = sum(r['status']=='filled' for r in events['fills'])
        rejected_count = sum(r['status']!='filled' for r in events['fills'])
        text += (f"验收摘要：实际成交 {filled_count} 笔，拒绝/未成交 {rejected_count} 笔，"
                 f"所有独立账户费用合计 {daily['fee'].sum():.6f} 元（不是单一策略成本）。"
                 '各区间样本日数及统计状态如下。\n\n'
                 '| 区间 | 市场日数 | 状态 |\n|---|---:|---|\n')
        for row in availability.iter_rows(named=True):
            status = 'not_run' if not row['n_days'] else 'insufficient_sample' if row['n_days']<200 else '见逐指标状态'
            text += f"| {row['segment']} | {row['n_days']} | {status} |\n"
        text += '\n'
        text += ('每个已运行区间有 16 分支（3 模型×raw/buffered×2成本，2基准×2成本）。'
                 'summary.csv 保留全部指标和负结果；daily.csv 给出独立重算净收益、仓位、现金、应收、费用、换手与拒单。'
                 '净值由现金＋原价持仓＋应收复核，成交额及费用由实际成交重算。该核对不是重新执行完整公司行为账本。\n\n'
                 'cached_metrics_check.csv 仅交叉检查上游缓存指标，缺失或不一致明确保留，报告数值始终使用账户重算。\n\n'
                 'intervals.csv 分别比较 all_pool、momentum20 两基准及每模型 buffered 对 raw。'
                 '每个区间一次传入全部16臂，按独立市场日历共用抽样索引；区块20，敏感性10/40，1000次，不删不利日期。'
                 '不足200日为 insufficient_sample；退化或不可靠区间及有效重复数完整保留，null 不是零。'
                 'cross_cost.csv 仅在两成本各自双指标均改善时记录共同点估计方向；合成或不可靠统计不会支持正式改善结论。'
                 '置信区间不是联合显著性检验或晋升门槛。\n\n'
                 '换手=每日买卖成交额之和/前日净值（不除以2）；累计费用为货币金额；费用比率和不等于可交易反事实收益损失。'
                 '成本差包含成本引起的拒单与份额差异。coverage.csv 按 in_u/in_s/in_c 标志计数，'
                 'factor_coverage.csv 给出U内24个原始因子逐日有限值覆盖，'
                 'candidate_coverage.csv 保留全部策略日有效性与失败原因；execution-diagnostics.json 保存拒单及执行偏离。\n\n'
                 '边界：数据语义及真实准入不因哈希校验而认证；真实开关与待批准事项未改变。'
                 '当前账本拒绝评价区间内非交易日事件和跨评价起始登记权利，不静默排除后宣称完整结果。'
                 '没有正式最优模型，没有实盘指令。\n\n')
        for name in ('nav_drawdown','sharpe_cvar','exposures','cost_difference','annual_performance','data_coverage'):
            text += f'![{name}]({name}.png)\n\n'
        names = '|'.join(re.escape(path.name) for path in sorted(out.glob('*.csv')))
        text = re.sub(names,lambda match:f'[{match[0]}]({match[0]})',text)
        target=out/'研究报告.md';target.write_text(text,encoding='utf-8')
        atomic_json(out/'report-manifest.json',dict(schema_version=1,status='completed',
            input_kind=inputs['input_kind'],technical_only=synthetic,financial_conclusion='none',
            upstream_identity=manifest.get('identity'),account_count=len(specs),account_days=daily.height,
            inputs={name:sha256(contained(root,name)) for name in sorted(files)},
            outputs={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}))
        return target
    except Exception as exc:
        atomic_json(out/'report-manifest.json',dict(schema_version=1,status='failed',financial_conclusion='none',error=str(exc)))
        (out/'失败报告.md').write_text('# ETF报告未完成\n\n'+str(exc)+'\n\n不得将现存局部图表作为完整结果。',encoding='utf-8')
        raise
