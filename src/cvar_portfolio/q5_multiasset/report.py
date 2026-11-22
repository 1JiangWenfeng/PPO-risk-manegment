"""Read-only persisted-evidence adapter and bounded Chinese report exports.

The pending run can receive its nine declared report outputs. A sealed run can
only be exported to a separate directory. No audit, inference or replay runs here.
"""
import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_inputs import manifest, read_json, require
from .evaluation import _bool_column, _dates, evaluate, paired_intervals, summarize_returns, target_turnover


OUTPUTS = ('metrics.json','annual_metrics.csv','comparisons.json','report.md',
           'figures/nav.png','figures/drawdown.png','figures/weights.png',
           'figures/risk.png','figures/corrections_costs.png')
PAIRS = (('R1','R0'),('R2','R1'),('R2','R0'))
LIMITATIONS = (
    '本报告为未认证本地研究，2024—2026评价区间已被查看，属于非盲描述性证据；不用于调参或模型晋升。',
    '真实时点、复权、历史交易状态、整手/T+1与公司行为未认证；数量步长和每边费用为冻结研究假设，不能称真实执行验收。',
    '首日现金收益计入完整期；次观察日收盘成交，末日不强制清仓。分年数据可为不完整自然年。',
    '预测条件CVaR来自历史情景和冻结预算；实现日CVaR95来自实际扣费日收益，二者不是同一统计量。',
    'CBA00621为不可下单的指数代理，B0为数量账本代理参照。B1−B0是改用511010 ETF序列的总变化，混有久期、暴露和收益口径差异，不能解释为单独费用或封装效应。',
    'R0−B1包含黄金和配置变化，不能解释为独立选股alpha；夏普和实现CVaR需联合判断，不能只选有利指标。',
    '20日循环块、1000次、seed=20261121；各次两账户共用索引，零方差夏普计无效，不补零、不重抽。仅三项预定配对；95%区间未作多重检验校正。',
    '失败、截断、日历缺日或独立审计未通过的账户仅列截止诊断，不参加完整期排名与配对比较。',
)


def _clean(value):
    if isinstance(value,dict):
        return {str(k):_clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value,(np.integer,)):
        return int(value)
    if isinstance(value,(np.bool_,)):
        return bool(value)
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_json(path, value):
    with path.open('w',encoding='utf-8') as stream:
        _write_value(stream,value)
        stream.write('\n')


def _write_value(stream,value):
    """Strict JSON, recursively streaming disk-backed record sequences."""
    if isinstance(value,dict):
        stream.write('{')
        for i,key in enumerate(sorted(value)):
            if i:stream.write(',')
            stream.write(json.dumps(str(key),ensure_ascii=False)+':')
            _write_value(stream,value[key])
        stream.write('}')
    elif isinstance(value,(Sequence,np.ndarray)) and not isinstance(value,(str,bytes)):
        stream.write('[')
        for i,item in enumerate(value):
            if i:stream.write(',')
            _write_value(stream,item)
        stream.write(']')
    else:
        json.dump(_clean(value),stream,ensure_ascii=False,allow_nan=False)


def _write_metrics(path,summary,payloads):
    """Keep the exact JSON object while copying one account payload at a time."""
    with path.open('w',encoding='utf-8') as stream:
        stream.write('{')
        for i,key in enumerate(sorted(summary)):
            if i:stream.write(',')
            stream.write(json.dumps(key)+':')
            if key!='accounts':
                json.dump(summary[key],stream,ensure_ascii=False,allow_nan=False)
                continue
            stream.write('{')
            for j,arm in enumerate(sorted(summary['accounts'])):
                if j:stream.write(',')
                stream.write(json.dumps(arm)+':')
                with (payloads/(arm+'.json')).open(encoding='utf-8') as source:
                    shutil.copyfileobj(source,stream,length=1024*1024)
            stream.write('}')
        stream.write('}\n')


def _csv(path):
    return pd.read_csv(path,float_precision='round_trip')


def _audit(path):
    return read_json(path) if path.is_file() else dict(passed=False,errors=['missing audit evidence'])


def _passed(value):
    return value.get('passed') is True and value.get('engineering_integrity') is True


def asset_contributions(ledger, positions, prices, initial):
    """PnL uses actual PRECEDING quantities, including assets sold today.

    No end-weight approximation. Cash earns zero. Fees are a separate negative
    contribution and daily/cumulative PnL must conserve the booked NAV change.
    """
    dates = _dates(ledger)
    require(not prices.duplicated(['date','code']).any(), 'duplicate price endpoint')
    lookup = prices.set_index(['date','code']).research_price
    previous = {c:float(q) for c,q in initial['units'].items() if q > 0}
    previous_day = int(initial['date'])
    byday = {int(day):dict(zip(rows.code,rows.units)) for day,rows in positions.groupby('date')} if len(positions) else {}
    totals,daily = {},[]
    for row in ledger.itertuples(index=False):
        gross = 0.
        asset_day = {}
        for code,units in previous.items():
            require(np.isfinite(units) and units > 0, 'invalid preceding units')
            try:
                p0,p1 = float(lookup.loc[(previous_day,code)]),float(lookup.loc[(int(row.date),code)])
            except KeyError as error:
                raise ValueError(f'missing price endpoint {code} {previous_day}/{row.date}') from error
            require(np.isfinite([p0,p1]).all() and p0 > 0 and p1 > 0, 'invalid price endpoint')
            contribution = units*(p1-p0)
            asset_day[code] = contribution
            totals[code] = totals.get(code,0.)+contribution
            gross += contribution
        net = float(row.nav-row.previous_nav)
        error = gross-float(row.fees)-net
        require(abs(error) <= 1e-6+abs(row.nav)*1e-12, 'asset contribution PnL conservation')
        daily.append(dict(date=int(row.date),gross_by_asset=asset_day,gross_pnl=gross,
                          fees=float(row.fees),net_pnl=net,reconciliation_error=error))
        previous = byday.get(int(row.date),{})
        previous_day = int(row.date)
    fees = float(ledger.fees.sum())
    net = float(ledger.nav.iloc[-1]-ledger.previous_nav.iloc[0])
    return dict(method='actual preceding units * price change; zero-yield cash; fees separate',
        gross_by_asset=totals,fees=fees,net_pnl=net,
        reconciliation_error=float(sum(totals.values())-fees-net),daily=daily)


def _exposures(ledger, positions):
    result = pd.DataFrame(0.,index=ledger.date,columns=['stock','treasury','gold','cash'])
    result['cash'] = ledger.cash.to_numpy()/ledger.nav.to_numpy()
    if len(positions):
        values = positions.groupby(['date','class']).weight.sum().unstack(fill_value=0.)
        result.loc[values.index,values.columns] = values
    return result


def _held_prices(run, ledger, positions, initial):
    # Predicate pushdown avoids loading the full stock/history price panel once
    # for every account. Only two columns plus join keys are materialized.
    codes = sorted(set(positions.code) | set(initial['units'])) if 'code' in positions else sorted(initial['units'])
    if not codes:
        return pd.DataFrame(columns=['date','code','research_price'])
    days = [int(initial['date']),*ledger.date.astype(int).tolist()]
    return pd.read_parquet(run/'inputs/prices.parquet',columns=['date','code','research_price'],
                           filters=[('code','in',codes),('date','in',days)])


def _execution_diagnostics(run, ledger, positions, orders, fills, targets):
    correction_ids = {t['order_id'] for t in targets if t.get('reason') in ('risk','weekly_and_risk')
                      and t.get('outcome') == 'scheduled'}
    correction_fills = fills.loc[fills.order_id.isin(correction_ids)] if len(fills) else fills
    correction_orders = orders.loc[orders.order_id.isin(correction_ids)] if len(orders) else orders
    diagnostics = dict(order_request_rows=len(orders),
        unfilled_absolute_units=float(orders.unfilled_delta.abs().sum()) if len(orders) else 0.,
        note='unfilled units aggregate different instruments; not money or risk exposure',
        corrective_order_ids=sorted(correction_ids),
        executed_corrective_order_count=int(correction_orders.order_id.nunique()) if len(correction_orders) else 0,
        filled_corrective_order_count=int(correction_fills.order_id.nunique()) if len(correction_fills) else 0,
        corrective_fees=float(correction_fills.fee.sum()) if len(correction_fills) else 0.,
        corrective_signal_count=sum(t.get('reason') in ('risk','weekly_and_risk') and
            t.get('outcome') == 'scheduled' for t in targets))
    if len(orders):
        blocked = (~_bool_column(orders.can_sell)) & (orders.units_before > 0)
        diagnostics.update(sell_locked_order_rows=int(blocked.sum()),
            sell_locked_order_days=int(orders.loc[blocked,'date'].nunique()))
    else:
        diagnostics.update(sell_locked_order_rows=0,sell_locked_order_days=0)
    # These are holdings-level daily locks, including no-order days; order
    # refusal rows alone cannot measure all locked portfolio exposure.
    quote_path = run/'inputs/quote_status.parquet'
    diagnostics['held_sell_locks'] = None
    if len(positions) and quote_path.is_file():
        flags = pd.read_parquet(quote_path,columns=['date','code','can_sell'],filters=[
            ('code','in',sorted(set(positions.code))),('date','in',ledger.date.astype(int).tolist())])
        joined = positions.merge(flags,on=['date','code'],how='left',validate='one_to_one')
        require(joined.can_sell.notna().all(), 'missing held quote-status evidence')
        locked = joined.loc[~_bool_column(joined.can_sell)]
        weights = locked.groupby('date').weight.sum().reindex(ledger.date,fill_value=0.)
        diagnostics['held_sell_locks'] = dict(position_days=len(locked),
            dates=int(locked.date.nunique()),mean_weight=float(weights.mean()),maximum_weight=float(weights.max()))
    elif positions.empty:
        diagnostics['held_sell_locks'] = dict(position_days=0,dates=0,mean_weight=0.,maximum_weight=0.)
    else:
        diagnostics['held_sell_locks_reason'] = 'missing quote-status evidence; unknown, not zero'
    return diagnostics


def _format(value, percentage=False):
    if value is None:
        return '无定义'
    return f'{value:.2%}' if percentage else f'{value:.4f}'


def _markdown(metrics, annual, comparisons):
    calibration = metrics['calibration']
    points = calibration['points']
    qualified = sum(p.get('status') == 'qualified' for p in points)
    budget_text = _format(calibration['evidence']['budget'],True)
    rows = ['# Q5股债金分层配置回测报告','',
            '证据类型：'+metrics['evidence_kind']+'。'+('仅合成工程示例，不代表真实八账户研究。' if metrics['evidence_kind']=='synthetic_engineering' else '未认证本地研究。'),'',
            '整体报告状态：'+metrics['report_status']+'；失败或截断账户仅作截止诊断。','',
            '## 全期绩效与截止诊断','',
            '|账户|状态/资格|起止日|天数|几何年化|净夏普|实现日CVaR95|最大回撤|',
            '|---|---|---|---:|---:|---:|---:|---:|']
    for arm,m in metrics['accounts'].items():
        label = '完整期可比较' if m['comparison_eligible'] else '截止诊断，不排名'
        rows.append(f"|{arm}|{m['status']}/{label}|{m.get('start_date','—')}—{m.get('end_date','—')}|{m.get('days',0)}|{_format(m.get('annualized_return'),True)}|{_format(m.get('sharpe'))}|{_format(m.get('realized_cvar95'),True)}|{_format(m.get('max_drawdown'),True)}|")
        if m['diagnostic_reasons']:
            rows.extend(['',f"{arm}诊断："+'；'.join(m['diagnostic_reasons'])+'。',''])
    rows.extend(['','## 分年绩效','',
        '每年使用该年实际观察日数进行几何年化；不完整年份明确列起止日期，不冒充完整自然年。','',
        '|账户|年|起止日|天数|几何年化|净夏普|实现CVaR95|资格|','|---|---:|---|---:|---:|---:|---:|---|'])
    for m in annual:
        rows.append(f"|{m['arm']}|{m['year']}|{m['start_date']}—{m['end_date']}|{m['days']}|{_format(m['annualized_return'],True)}|{_format(m['sharpe'])}|{_format(m['realized_cvar95'],True)}|{'完整期账户' if m['comparison_eligible'] else '截止诊断'}|")
    rows.extend(['','## 三项预定配对','',
        '差值均为前者减后者；夏普提高、实现CVaR95降低才是点估计共同改善。净夏普采用日均值/样本标准差×√252，年化收益采用完整期n日几何增长。'])
    for name,pair in comparisons['pairs'].items():
        if not pair['available']:
            rows.extend(['',f"- {name}：不可比较；{pair['reason']}。"])
        else:
            s,c = pair['sharpe'],pair['realized_cvar95']
            rows.extend(['',f"- {name}：{pair['conclusion']}。夏普差{_format(s['estimate'])}，95%区间[{_format(s['lower'])}, {_format(s['upper'])}]；实现CVaR差{_format(c['estimate'],True)}，95%区间[{_format(c['lower'],True)}, {_format(c['upper'],True)}]。无效重复：夏普{s['invalid_replicates']}，CVaR{c['invalid_replicates']}。"])
    rows.extend(['','## 仓位、费用、超限与锁仓','',
        '详细股债金/现金仓位分布（均值、范围及分位数）、双边总换手、首次建仓费用、连续超限事件、纠偏订单与实际成交费用见metrics.json。事件表为每日连续事件快照，触发数按独立event_id计数。',
        '半L1目标换手见metrics.json各账户target_turnover：信号时实际持仓（含全部旧仓）与现金，对比execution_asset_weights和显式semantic_active_cash；使用信号价、不重新归一化，首次建仓纳入。末日无后续执行目标保留逐条记录但不计合计及年化；年化分母为已入账观察日数，部分账户只作截止诊断。实际成交双边总换手独立保留于costs。',
        '全期最差日净收益与日期见metrics.json的worst_day_return、worst_day_date；分年同名字段见annual_metrics.csv。同值最差日取最早日期。','',
        '|账户|股票/债/金/现金平均仓位|费用|双边年化换手|独立超限事件|持续超限观察日最大值|','|---|---|---:|---:|---:|---:|'])
    for arm,m in metrics['accounts'].items():
        if 'exposure' in m:
            weights = '/'.join(_format(m['exposure'][k]['mean'],True) for k in ('stock','treasury','gold','cash'))
            rows.append(f"|{arm}|{weights}|{m['costs']['fees']:.2f}|{m['costs']['annualized_gross_turnover']:.4f}|{m['events']['trigger_count']}|{m['events']['maximum_duration_days']}|")
    rows.extend(['','锁仓指标区分订单拒绝与实际持仓不可卖；缺少持仓报价状态证据时标为未知，不能当作0。成交后冻结情景与当前监测情景分别报告，独立风险覆盖不足时不输出完整期金融通过结论。','',
        '## 固定预算校准与桥接归因','',
        f'固定预算B={budget_text}（收益率单位）；记录{len(points)}个计划校准点，其中明确标为qualified的合格点{qualified}个。仅2023合格周频点，三ETF等权条件CVaR中位数×1.0；未从评价期收益选择预算。原始校准状态、日期、各点风险和计算/来源哈希见metrics.json。','',
        '逐资产收益贡献使用实际期初数量×当日价格变化，交易费用单列，并逐日及全期核对总损益守恒。具体金额见metrics.json，不以期末权重乘收益替代。','',
        'B1−B0与R0−B1仅为描述性桥接，未加入额外Bootstrap检验。桥接净损益差与各资产贡献差、费用差分别留存。','',
        '## 数据与结论限制',''])
    rows.extend('- '+text for text in LIMITATIONS)
    rows.extend(['','## 图表',''])
    rows.extend(f'![{label}](figures/{name}.png)' for label,name in
        [('净值','nav'),('回撤','drawdown'),('实际股债金与现金仓位','weights'),('预测CVaR与固定预算','risk'),('纠偏与累计费用','corrections_costs')])
    return '\n'.join(rows)+'\n'


def _figures(out, views, budget):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei','SimHei','Noto Sans CJK SC') if f in available),'DejaVu Sans')
    with plt.rc_context({'font.family':font,'axes.unicode_minus':False}):
        for name in ('nav','drawdown','weights','risk','corrections_costs'):
            n = max(1,len(views)) if name in ('weights','risk','corrections_costs') else 1
            fig,axes = plt.subplots(n,1,figsize=(10,3*min(n,8)),squeeze=False)
            axes = axes.ravel()
            for i,(arm,v) in enumerate(views.items()):
                l = v['ledger']
                x = pd.to_datetime(l.date.astype(str),format='%Y%m%d')
                ax = axes[i] if n > 1 else axes[0]
                label = arm+('（截止诊断）' if not v['eligible'] else '')
                if name == 'nav':
                    ax.plot(x,l.nav/l.previous_nav.iloc[0],label=label)
                elif name == 'drawdown':
                    running = np.maximum.accumulate(np.r_[l.previous_nav.iloc[0],l.nav.to_numpy()])[1:]
                    ax.plot(x,l.nav/running-1,label=label)
                elif name == 'weights':
                    e = v['exposure']
                    ax.stackplot(x,*[e[k] for k in e],labels=['股票','国债','黄金','现金'])
                    ax.set_ylim(0,1.02)
                    ax.set_title(label+' 实际仓位')
                elif name == 'risk':
                    mon = v['monitor']
                    mx = pd.to_datetime(mon.date.astype(str),format='%Y%m%d')
                    ax.plot(mx,mon.current_cvar,label='当前预测CVaR')
                    ax.plot(mx,mon.order_cvar,label='成交后冻结预测CVaR',alpha=.6)
                    ax.axhline(budget,color='black',linestyle='--',label='固定预算')
                    ax.set_title(label+' 条件风险预测（收益率单位）')
                else:
                    ax.plot(x,l.fees.cumsum(),label='累计实际费用（元）')
                    ax.plot(x,v['corrective_fees'].cumsum(),label='其中实际纠偏成交费用（元）')
                    corrections = [t['execution_date'] for t in v['targets'] if
                        t.get('reason') in ('risk','weekly_and_risk') and t.get('outcome')=='scheduled']
                    for j,day in enumerate(corrections):
                        ax.axvline(pd.to_datetime(str(day),format='%Y%m%d'),color='red',alpha=.3,
                                   label='纠偏订单计划执行日' if j==0 else None)
                    ax.set_title(label+' 纠偏订单与实际费用（计划订单可能拒单）')
                ax.legend(loc='best',fontsize=8)
            axes[0].set_title(axes[0].get_title() or {'nav':'净值（含首日现金）','drawdown':'实际净值回撤'}.get(name,''))
            fig.tight_layout()
            fig.savefig(out/'figures'/f'{name}.png',dpi=120)
            plt.close(fig)


def build_report(run: Path, out: Path) -> dict:
    """Consume manifest-covered evidence; write exactly nine report outputs.

    All input checks and calculations precede output creation. ``out == run``
    requires audit_pending and each derived path explicitly pending. Otherwise
    the export must be disjoint from the run and must not overwrite any output.
    """
    run,out = Path(run).resolve(),Path(out).resolve()
    inventory = manifest(run)
    if out == run:
        require(inventory['scope'] == 'audit_pending', 'sealed run is read-only; separate export required')
        require(set(OUTPUTS) <= set(inventory['pending_outputs']), 'report outputs must be explicitly pending')
    else:
        require(not out.is_relative_to(run) and not run.is_relative_to(out), 'export directory must be disjoint from run')
    require(not any((out/name).exists() for name in OUTPUTS), 'report export already exists')
    require(all((out/name).resolve().is_relative_to(out) for name in OUTPUTS), 'report output path escape')
    cfg = read_json(run/'config.json')
    require(cfg.get('mode') == 'local_research_unverified' and all(cfg.get(k) is False for k in
        ('data_certified','promotion_allowed','live_execution')), 'unverified research flags required')
    kind = read_json(run/'inputs/schema.json')['evidence_kind']
    require(kind in ('bound_research','synthetic_engineering'), 'explicit supported evidence kind required')
    calendar = _csv(run/'inputs/calendar.csv')
    days = _dates(calendar)
    start,end = [int(cfg[k].replace('-','')) for k in ('start','end')]
    expected = days[(days >= start)&(days <= end)].tolist()
    require(bool(expected), 'empty evaluation calendar')
    bound_complete = kind == 'synthetic_engineering' or (expected[0] == start and expected[-1] == end)
    input_audit = _audit(run/'audits/inputs.json')
    metrics = dict(schema_version=1,evidence_kind=kind,mode=cfg['mode'],nonblind=True,
                   data_certified=False,promotion_allowed=False,live_execution=False,
                   expected_dates=expected,accounts={},limitations=list(LIMITATIONS))
    annual,views,frames = [],{},{}
    account_payloads=tempfile.TemporaryDirectory(prefix='q5-report-accounts-',dir=run.parent)
    for arm in cfg['arms']:
        require(arm in ('T','G','S','B0','B1','R0','R1','R2'), 'unknown account arm')
        folder = run/'accounts'/arm
        status = read_json(folder/'status.json')
        require(status.get('arm') == arm, 'account status identity')
        l = _csv(folder/'ledger.csv')
        events,mon = [_csv(folder/(name+'.csv')) for name in ('events','monitor')]
        from .audit_stream import JsonRecords
        targets = JsonRecords(folder/'targets.jsonl')
        account_audit,risk_audit = [_audit(run/'audits'/name/(arm+'.json')) for name in ('accounts','risk')]
        reasons = []
        full = np.array_equal(l.date.to_numpy(),np.asarray(expected)) and bound_complete
        if not full:
            reasons.append('账本日期不等于冻结完整评价日历')
        if status.get('status') != 'completed':
            reasons.append('执行未完成：'+str(status.get('reason') or status.get('error_code') or status.get('status')))
        if not _passed(input_audit):
            reasons.append('输入独立审计未通过或缺失')
        if not _passed(account_audit) or account_audit.get('execution_completed') is not True:
            reasons.append('账户独立审计未通过或执行未完成')
        if not _passed(risk_audit) or risk_audit.get('risk_coverage_complete') is not True or risk_audit.get('execution_completed') is not True:
            reasons.append('风险独立审计/全日覆盖未通过或执行未完成')
        m = dict(status=status.get('status'),comparison_eligible=False,diagnostic_reasons=reasons,
                 audit_evidence=dict(inputs=input_audit,account=account_audit,risk=risk_audit))
        try:
            from .report_stream import stream_account, stream_target_turnover
            scratch = Path(account_payloads.name)/arm
            scratch.mkdir()
            streamed = stream_account(run,folder,l,events,cfg,targets,scratch)
            p = streamed['positions']
            m.update(streamed['metrics'])
            m['target_turnover'] = stream_target_turnover(targets,l.date,cfg.get('annualization',252),scratch/'turnover.jsonl')
            if streamed['execution_error'] is not None: raise streamed['execution_error']
            m['execution'] = streamed['execution']
            if streamed['contribution_error'] is not None: raise streamed['contribution_error']
            m['contributions'] = streamed['contributions']
            require(set(mon.date) == set(l.date) and not mon.date.duplicated().any(), 'monitor booked-day coverage')
            require(np.isfinite(mon[['current_cvar','current_excess']].to_numpy(float)).all(),
                    'current monitoring evidence must be finite, not unknown-as-zero')
            m['predicted_risk'] = dict(current_breach_days=int((mon.current_excess > cfg.get('risk_tolerance',2e-6)).sum()),
                frozen_breach_days=int((mon.order_excess > cfg.get('risk_tolerance',2e-6)).sum()),
                current_maximum=float(mon.current_cvar.max()),
                frozen_maximum=None if mon.order_cvar.isna().all() else float(mon.order_cvar.max()),
                scope='booked period diagnostic; full-period conclusion requires comparison_eligible',
                note='historical conditional predictions, distinct from realized net-return CVaR95')
        except (ValueError,KeyError,TypeError,ArithmeticError) as error:
            reasons.append('截止证据诊断：'+str(error))
        m['comparison_eligible'] = not reasons
        metrics['accounts'][arm] = m
        if 'days' in m:
            years = l.date.astype(int)//10000
            for year in sorted(years.unique()):
                section = l.loc[years == year]
                annual.append(dict(arm=arm,year=int(year),start_date=int(section.date.iloc[0]),
                    end_date=int(section.date.iloc[-1]),comparison_eligible=m['comparison_eligible'],
                    worst_day_date=int(section.date.iloc[int(np.argmin(section.daily_return.to_numpy()))]),
                    period_label='observed partial/full calendar year; see explicit dates',
                    **summarize_returns(section.daily_return.to_numpy(float),cfg.get('annualization',252))))
            views[arm] = dict(ledger=l,exposure=_exposures(l,p),monitor=mon,targets=targets,
                             corrective_fees=streamed['corrective_fees'],eligible=m['comparison_eligible'])
        l.attrs = dict(status=status.get('status'),execution_completed=(account_audit.get('execution_completed') is True and
            risk_audit.get('execution_completed') is True),risk_coverage_complete=risk_audit.get('risk_coverage_complete') is True,
            audit_passed=m['comparison_eligible'],expected_dates=expected,evidence_kind=kind)
        frames[arm] = l
        # The report's public metrics object retains all per-signal and per-day
        # detail, but plotting/bridge summaries do not hold eight copies in RAM.
        _write_json(Path(account_payloads.name)/(arm+'.json'),m)
        if 'contributions' in m:m['contributions'].pop('daily',None)
        if 'target_turnover' in m:m['target_turnover'].pop('signals',None)
    metrics['report_status'] = ('complete_evidence' if all(m['comparison_eligible'] for m in metrics['accounts'].values())
                                else 'partial_diagnostic_incomplete')
    comparisons = dict(schema_version=1,delta_definition='first minus second; lower realized_cvar95 is better',pairs={})
    for a,b in PAIRS:
        name = a+'−'+b
        if a not in frames or b not in frames:
            comparisons['pairs'][name] = dict(available=False,reason='预定账户缺失')
        else:
            try:
                comparisons['pairs'][name] = dict(available=True,**paired_intervals(frames[a],frames[b],cfg))
            except ValueError as error:
                comparisons['pairs'][name] = dict(available=False,reason=str(error))
    budget = read_json(run/'calibration/budget.json')
    points = _csv(run/'calibration/points.csv')
    require(np.isfinite(budget['budget']) and budget['budget'] > 0, 'finite positive frozen budget required')
    metrics['calibration'] = dict(evidence=budget,points=points.where(pd.notna(points),None).to_dict('records'))
    metrics['bridges'] = {}
    for a,b,note in [('B1','B0','ETF series versus index proxy; duration/exposure/return basis confounded'),
                      ('R0','B1','gold and allocation changes; not isolated alpha')]:
        ma,mb = metrics['accounts'].get(a,{}),metrics['accounts'].get(b,{})
        if ma.get('comparison_eligible') and mb.get('comparison_eligible'):
            ca,cb = ma['contributions'],mb['contributions']
            codes = set(ca['gross_by_asset']) | set(cb['gross_by_asset'])
            metrics['bridges'][a+'−'+b] = dict(available=True,note=note,net_pnl_delta=ca['net_pnl']-cb['net_pnl'],
                fee_delta=ca['fees']-cb['fees'],gross_asset_delta={c:ca['gross_by_asset'].get(c,0.)-cb['gross_by_asset'].get(c,0.) for c in sorted(codes)},
                sharpe_delta=None if ma['sharpe'] is None or mb['sharpe'] is None else ma['sharpe']-mb['sharpe'],
                realized_cvar95_delta=ma['realized_cvar95']-mb['realized_cvar95'])
        else:
            metrics['bridges'][a+'−'+b] = dict(available=False,note=note,reason='完整期可比较账户不足')
    metrics = _clean(metrics)
    text = _markdown(metrics,annual,comparisons)
    # Recheck the input inventory immediately before writing. No manifest,
    # status or audit file is modified by this adapter.
    manifest(run)
    out.mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    _write_metrics(out/'metrics.json',metrics,Path(account_payloads.name))
    account_payloads.cleanup()
    annual_frame = pd.DataFrame(annual)
    if 'metric_reasons' in annual_frame:
        annual_frame['metric_reasons'] = annual_frame.metric_reasons.map(lambda value:json.dumps(value,sort_keys=True,allow_nan=False))
    annual_frame.to_csv(out/'annual_metrics.csv',index=False,encoding='utf-8',na_rep='')
    _write_json(out/'comparisons.json',comparisons)
    (out/'report.md').write_text(text,encoding='utf-8')
    _figures(out,views,float(budget['budget']))
    return dict(schema_version=1,outputs=list(OUTPUTS),complete_accounts=[a for a,m in metrics['accounts'].items()
        if m['comparison_eligible']],diagnostic_accounts=[a for a,m in metrics['accounts'].items() if not m['comparison_eligible']])
