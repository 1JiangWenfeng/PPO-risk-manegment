"""Explicitly authorized, unverified ETF research; never fabricates evidence.

The strict pipeline is unchanged. This runner reuses its mathematical/account
functions, with separate assumptions, output identities, and a non-freezable mode.
"""
from datetime import date, datetime
from decimal import Decimal, ROUND_DOWN
from pathlib import Path, PureWindowsPath
from zoneinfo import ZoneInfo
import csv
import json
import math
import time
import traceback

import polars as pl

from ..etf.artifacts import atomic_json, sha256, fingerprint
from ..etf.data import read_quotes
from ..etf.local_research import ISSUERS
from .protocol import load_protocol, TABLE_SCHEMAS
from .data import CALENDAR_SCHEMA
from .universe import eligibility
from .signals import industry_returns, score_industries
from .schedule import weekly_schedule, select_treasury
from .allocation import build_targets
from .account import simulate_rotation
from .evaluation import evaluate_account
from .audit import audit_run

ROOT = Path(__file__).resolve().parents[3]
MODE = 'local_research_unverified'
TZ = ZoneInfo('Asia/Shanghai')


def classify(name, spec):
    if not isinstance(name, str) or not name.strip():
        return None, None, 'missing_name'
    text = name.upper().replace('(退市)', '').replace('（退市）', '')
    for issuer in sorted(ISSUERS, key=len, reverse=True):
        text = text.replace(issuer, '')
    if any(t in text for t in spec['excluded_tokens']):
        return None, None, 'excluded_asset_or_foreign'
    if '国债' in text:
        return 'treasury', '国债', 'name_proxy_only'
    if '债' in text:
        return None, None, 'other_bond'
    special = {v for k, v in spec['specific_phrases'].items() if k in text}
    if special:
        if len(special) == 1 and None not in special:
            return 'industry', next(iter(special)), 'name_proxy_only'
        return None, None, 'ambiguous_or_cross_sector'
    if any(t in text for t in spec['cross_sector_tokens']):
        return None, None, 'broad_style_or_cross_sector'
    hits = {g for g, tokens in spec['industry_groups'].items() if any(t in text for t in tokens)}
    # A broad power word inside the equipment label is not a second industry.
    if '电力设备' in text:
        hits.discard('公用事业')
    if len(hits) == 1:
        return 'industry', next(iter(hits)), 'name_proxy_only'
    return None, None, 'ambiguous_name' if hits else 'unknown_name'


def prepare(raw, days, spec):
    """First-observation anchors and same-row identities; no future backfill."""
    prior_day = dict(zip(days[1:], days[:-1]))
    panel, prices, classifications, events = [], [], [], []
    for frame in raw.partition_by('ts_code'):
        anchor = None
        previous = None
        for row in frame.sort('trade_date').to_dicts():
            d, code = row['trade_date'], row['ts_code']
            asset, group, reason = classify(row['name_snapshot'], spec)
            value = row['close'] * row['adj_factor']
            if not math.isfinite(value) or value <= 0:
                raise ValueError('invalid observed adjusted price: ' + code + ':' + str(d))
            if anchor is None:
                anchor = value
            unit = value / anchor
            consecutive = previous is not None and prior_day.get(d) == previous[0]
            if consecutive:
                delta = value / previous[1] - 1 - row['pct_chg'] / 100
                if abs(delta) > .005:
                    events.append(dict(trade_date=d, ts_code=code, adjusted_return=value / previous[1] - 1,
                                       pct_return=row['pct_chg']/100, difference=delta, treatment='retain_unverified_price'))
            prices.append(dict(trade_date=d, ts_code=code, unit_price=unit,
                               asset_type=asset or 'unclassified', group_id=group,
                               tradable=row['volume_lots'] > 0 and row['amount_cny'] > 0))
            classifications.append(dict(trade_date=d, ts_code=code, name_snapshot=row['name_snapshot'],
                                        asset_type=asset, group_id=group, reason=reason))
            if asset:
                panel.append(dict(trade_date=d, ts_code=code, group_id=group, asset_type=asset,
                    unit_price=unit, amount_cny=row['amount_cny'],
                    quote_known_at=datetime(d.year,d.month,d.day,18,tzinfo=TZ),
                    return_valid=consecutive, observed=True,
                    tradable=row['volume_lots']>0 and row['amount_cny']>0))
            previous = (d, value)
    return (pl.DataFrame(panel, schema=TABLE_SCHEMAS['admitted']).sort(['trade_date','ts_code']),
            pl.DataFrame(prices, infer_schema_length=None),
            pl.DataFrame(classifications, infer_schema_length=None),
            pl.DataFrame(events, schema={'trade_date':pl.Date,'ts_code':pl.String,'adjusted_return':pl.Float64,
                'pct_return':pl.Float64,'difference':pl.Float64,'treatment':pl.String}))


def decimal_targets(frame):
    result = {}
    for r in frame.to_dicts():
        result.setdefault(r['signal_date'], {})[r['ts_code']] = Decimal(str(r['weight'])).quantize(
            Decimal('0.000000000000001'), rounding=ROUND_DOWN)
    for weights in result.values():
        excess = sum(weights.values()) - 1
        if excess > Decimal('1e-12'):
            raise ValueError('target budget exceeded')
        if excess > 0:
            weights[max(weights,key=weights.get)] -= excess
    return result


def _typed(rows):
    return pl.DataFrame([{k:date.fromisoformat(v) if k in ('date','price_as_of') and isinstance(v,str)
                         else v for k,v in r.items()} for r in rows], infer_schema_length=None)


def run(spec_path, out):
    spec_path = Path(spec_path).resolve(); out = Path(out).resolve()
    allowed = (ROOT/'artifacts/etf-industry-rotation').resolve()
    if not out.is_relative_to(allowed) or out == allowed:
        raise ValueError('output must be a new child of ETF rotation artifacts')
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    if (spec['mode'] != MODE or spec['data_certified'] is not False or spec['promotion_allowed'] is not False
            or spec['evaluation_allowed'] is not False or spec['read_price_end'] != '2023-12-31'):
        raise ValueError('research mode cannot certify, promote or open evaluation')
    config = load_protocol(ROOT/spec['base_protocol'])
    manifest_path = ROOT/config['source_manifest']
    if sha256(manifest_path) != config['source_manifest_sha256']:
        raise ValueError('source manifest changed')
    implementation = {str(p.relative_to(ROOT)):sha256(p) for directory in ('etf_rotation','etf')
                      for p in (ROOT/'src/cvar_portfolio'/directory).glob('*.py')}
    implementation['scripts/run_etf_rotation_local_research.py'] = sha256(ROOT/'scripts/run_etf_rotation_local_research.py')
    identity = dict(mode=MODE, config_sha256=sha256(spec_path), protocol_sha256=sha256(ROOT/spec['base_protocol']),
                    implementation=implementation, source_manifest_sha256=sha256(manifest_path))
    if out.exists():
        raise ValueError('unique output required; preserve prior runs')
    out.mkdir(parents=True)
    atomic_json(out/'research-config.json',spec)
    status = dict(status='running', identity=identity, identity_sha256=fingerprint(identity), data_certified=False,
                  final_is_blind=False,promotion_allowed=False, certified_freeze_allowed=False, completed_accounts=0)
    atomic_json(out/'manifest.json',status)
    start = time.perf_counter()
    def log(message):
        print(message, flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as stream:
            stream.write(f'{time.perf_counter()-start:.1f}s {message}\n')
    try:
        inventory = list(csv.DictReader(manifest_path.open(encoding='utf-8-sig',newline='')))
        dates = sorted(datetime.strptime(PureWindowsPath(r['path']).name[:8],'%Y%m%d').date() for r in inventory)
        end = date.fromisoformat(spec['read_price_end'])
        selected = [r for r in inventory if config['warmup_start'].replace('-','') <= PureWindowsPath(r['path']).name[:8] <= end.strftime('%Y%m%d')]
        atomic_json(out/'source-files.json',{r['path']:r['sha256'] for r in selected})
        # Post-2023 filenames only supply next-day settlement metadata, never prices.
        calendar = pl.DataFrame([dict(trade_date=d,known_at=datetime(2015,1,1,tzinfo=TZ),
                     source_sha256=config['source_manifest_sha256']) for d in dates],schema=CALENDAR_SCHEMA)
        daily = calendar.filter(pl.col('trade_date') <= end)
        history_days = daily['trade_date'].to_list()
        days = [d for d in history_days if d >= date.fromisoformat(config['development'][0])]
        log('read and verify local development quotes')
        raw = read_quotes(Path(config['source_root']),manifest_path,date.fromisoformat(config['warmup_start']),end)
        raw_summary = dict(rows=raw.height,codes=raw['ts_code'].n_unique(),files=len(selected),
                           start=raw['trade_date'].min(),end=raw['trade_date'].max(),post2023_price_files_read=0)
        log('prepare same-row unverified sector identities and research units')
        panel, prices, classification, events = prepare(raw,history_days,spec)
        del raw
        for name, frame in dict(panel=panel,prices=prices,classification=classification,events=events,calendar=calendar).items():
            frame.write_parquet(out/f'{name}.parquet')
        coverage = classification.group_by(['asset_type','group_id','reason']).agg(pl.len().alias('rows'),pl.col('ts_code').n_unique().alias('codes')).sort(['asset_type','group_id','reason'])
        coverage.write_csv(out/'coverage.csv')
        log(f'eligibility: {panel.height} rows, {panel["ts_code"].n_unique()} candidate codes')
        eligible = eligibility(panel,daily,config)
        eligible.write_parquet(out/'eligible.parquet')
        log('build lagged-member industry returns and 60-day scores')
        returns,members = industry_returns(panel,eligible,daily)
        scores = score_industries(returns,daily)
        schedule = weekly_schedule(calendar,days[0],days[-1])
        before = max(d for d in dates if d<days[0])
        treasury = select_treasury(eligible,before)
        treasury.update(data_certified=False,selection_basis='same-row names and pre-development liquidity only')
        atomic_json(out/'treasury.json',treasury)
        for name, frame in dict(returns=returns,members=members,scores=scores,schedule=schedule).items():
            frame.write_parquet(out/f'{name}.parquet')
        # Filter to signal dates before the unchanged allocation function to avoid repeated irrelevant row conversion.
        signal_eligible = eligible.filter(pl.col('date').is_in(schedule['signal_date'].implode()))
        target_tables = {}
        for arm in config['accounts']:
            target, diag = build_targets(scores,signal_eligible,schedule,treasury['code'],arm)
            target.write_parquet(out/f'targets-{arm}.parquet')
            diag.write_parquet(out/f'allocation-{arm}.parquet')
            target_tables[arm] = target
        traded = sorted({r['ts_code'] for frame in target_tables.values() for r in frame.to_dicts()})
        needed_start = min(before,schedule['signal_date'].min())
        market = {}
        for r in prices.filter(pl.col('ts_code').is_in(traded) & (pl.col('trade_date') >= needed_start)).to_dicts():
            market.setdefault(r['trade_date'],{})[r['ts_code']] = dict(price=Decimal(str(r['unit_price'])),
                observed=True,valid=True,tradable=r['tradable'],
                asset_type='equity' if r['asset_type']=='industry' else r['asset_type'],group_id=r['group_id'])
        next_date = dict(zip(dates[:-1],dates[1:]))
        frozen = dict(initial_cash=config['initial_cash'],unit_step=config['unit_step'],days=days,schedule=schedule.to_dicts(),
            market=[dict(date=d,quotes=q) for d,q in sorted(market.items())],
            next_date=[dict(date=d,next_date=n) for d,n in sorted(next_date.items())],data_certified=False,mode=MODE)
        tables = []; audits = {}
        for arm, frame in target_tables.items():
            targets = decimal_targets(frame)
            for cost in config['costs']:
                name = f'{arm}__cost_{cost}'; dest = out/name; dest.mkdir()
                log('backtest '+name)
                result = simulate_rotation(days,schedule,market,targets,Decimal(config['initial_cash']),
                    Decimal(cost),Decimal(config['unit_step']),next_date,arm=arm,account_id=f'{MODE}:{name}')
                atomic_json(dest/'account.json',result)
                atomic_json(dest/'audit-inputs.json',dict(frozen,cost=cost))
                if result['failure']:
                    raise ValueError('incomplete account: '+str(result['failure']))
                metrics = evaluate_account(_typed(result['ledger']),float(config['initial_cash']),
                    fills=_typed(result['fills']),positions=_typed(result['positions']),diagnostics=_typed(result['diagnostics']))
                metrics.write_parquet(dest/'metrics.parquet')
                log('independent ledger and saved metrics audit '+name)
                audit = audit_run(dest)
                if audit.get('audit_scope') != 'full_persisted_metrics' or audit.get('metrics_audit') != 'passed':
                    raise ValueError('full audit required')
                atomic_json(dest/'audit.json',audit); audits[name]=audit
                tables.append(metrics.with_columns(pl.lit(name).alias('account'),pl.lit(MODE).alias('evidence_status')))
                status['completed_accounts'] += 1; atomic_json(out/'manifest.json',status)
        metrics = pl.concat(tables)
        metrics.write_csv(out/'metrics.csv'); metrics.write_parquet(out/'metrics.parquet')
        atomic_json(out/'audits.json',audits)
        summary = dict(raw=raw_summary,mode=MODE,data_certified=False,promotion_allowed=False,account_days=len(days),
            schedule_count=schedule.height,candidate_codes=panel['ts_code'].n_unique(),
            industry_groups=panel.filter(pl.col('asset_type')=='industry')['group_id'].n_unique(),
            target_codes=traded,treasury=treasury,price_discrepancies=events.height,
            metrics=metrics.filter(pl.col('period')=='all').to_dicts())
        atomic_json(out/'summary.json',summary)
        make_report(out,summary)
        status.update(status='completed',elapsed_seconds=time.perf_counter()-start)
        log('completed six audited unverified research accounts')
    except Exception as exc:
        status.update(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-start)
        raise
    finally:
        status['outputs']={str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
        atomic_json(out/'manifest.json',status)
    return status


def make_report(out,summary):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    labels={'rotation':'行业轮动','all_industries':'行业等权','treasury_hold':'国债持有'}
    lines=['# 本地ETF行业轮动研究回测','',
        '**真实本地行情、数据口径未认证；2021—2023开发期已查看，不是盲测。**',
        '当行简称分类、供应商复权因子、18时可得及文件日期日历均为研究假设；不能保证无历史修订或幸存者偏差。',
        '复用冻结规则与独立账户审计；CVaR为事后单日95%尾部损失，不是显式约束。研究单位不是交易所真实份额。','',
        f'账户各{summary["account_days"]}日，周信号{summary["schedule_count"]}次；固定国债代码{summary["treasury"]["code"]}，开发期前选定。','',
        '|策略|每边成本|年化净收益|净夏普|日CVaR95|最大回撤|平均股票仓位|平均现金仓位|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary['metrics']:
        arm,cost=r['account'].split('__cost_')
        sharp='未定义' if r['sharpe'] is None else f'{r["sharpe"]:.3f}'
        lines.append(f'|{labels[arm]}|{float(cost)*10000:g}bp|{r["annualized_return"]:.2%}|{sharp}|{r["cvar_loss"]:.3%}|{r["max_drawdown"]:.2%}|{r["mean_equity_exposure"]:.2%}|{r["mean_cash_exposure"]:.2%}|')
    for kind in ['nav','drawdown','exposure','rolling-vol','industry-weights']:
        fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
        for ax,r in zip(axes.flat,summary['metrics']):
            data=json.loads((out/r['account']/'account.json').read_text(encoding='utf-8'))
            ledger=data['ledger']; ds=[date.fromisoformat(x['date']) for x in ledger]
            nav=np.array([float(x['nav'])/1e6 for x in ledger])
            if kind=='nav': ax.plot(ds,nav)
            elif kind=='drawdown': ax.plot(ds,nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1)
            elif kind=='exposure':
                for bucket in ['equity','treasury','cash']: ax.plot(ds,[float(x['actual_'+bucket]) for x in ledger],label=bucket)
                ax.legend(fontsize=7)
            elif kind=='rolling-vol':
                ret=nav/np.r_[1.,nav[:-1]]-1
                vol=[np.std(ret[i-59:i+1],ddof=1)*np.sqrt(252) if i>=59 else np.nan for i in range(len(ret))]
                ax.plot(ds,vol)
            else:
                groups=sorted({p['group_id'] for p in data['positions'] if p['asset_type']=='equity' and p['group_id']})
                values={g:{d:0. for d in ds} for g in groups}; navs={x['date']:float(x['nav']) for x in ledger}
                for p in data['positions']:
                    if p['asset_type']=='equity' and p['group_id'] in values:
                        values[p['group_id']][date.fromisoformat(p['date'])]+=float(p['value'])/navs[p['date']]
                if groups: ax.stackplot(ds,*[[values[g][d] for d in ds] for g in groups],labels=groups); ax.legend(fontsize=5,ncol=3)
                else: ax.text(.25,.5,'无股票行业持仓',transform=ax.transAxes)
            arm,cost=r['account'].split('__cost_')
            ax.set_title(f'{labels[arm]} / 每边{float(cost)*10000:g}bp',fontsize=10)
            ax.grid(alpha=.2)
        fig.suptitle(f'本地ETF研究（未认证）2021—2023 / {kind}')
        fig.tight_layout(); fig.savefig(out/f'{kind}.png',dpi=130); fig.savefig(out/f'{kind}.svg'); plt.close(fig)
        lines.extend(['',f'![{kind}]({kind}.png)'])
    lines.extend(['','完整逐年指标见metrics.csv；逐日账本、订单、成交、拒单、持仓及独立审计见各账户目录。',
        '股票仓位与现金暴露不同，夏普/CVaR差异不能全部归因于选行业能力。固定数量订单不因次日价格变化自动缩小，资金不足可整单拒绝。',
        '价格缺失保留过去估值并标记；观测到的复权收益异常只记录，不按结果修补。数据认证缺口保持，不晋升模型。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
