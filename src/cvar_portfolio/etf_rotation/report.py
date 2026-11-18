"""只呈现清单绑定且独立审计通过的账户；证据阻断只交付状态。"""
import csv
from html import escape
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..etf.artifacts import atomic_json, contained, sha256, validate_manifest


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def report_label(mode, complete, evidence_passed):
    if mode == 'synthetic':
        return '合成工程验收，不能解释为金融绩效 (synthetic)'
    if not evidence_passed:
        return '数据证据未闭合，真实严格评价未运行'
    if not complete:
        return '账户不完整，仅故障诊断'
    return '冻结协议的非盲历史研究；非实盘成交认证'


def _stage(root, name):
    paths = sorted((root/name).glob('attempt-*/manifest.json'))
    if not paths:
        raise ValueError(f'{name} manifest required')
    path = paths[-1]
    return path, _read(path)


def _bound(root, manifest, path):
    name = str(path.relative_to(root))
    if name not in manifest['outputs'] or sha256(path) != manifest['outputs'][name]:
        raise ValueError('report source not bound or changed: ' + name)
    return path


def _table(dest, name, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with (dest/name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def _chart(path, title, accounts, series):
    """Six readable panels. Nulls split paths; rolling warmup remains blank."""
    colors = ['#215a9a', '#d26d20', '#37804b', '#8c5bab', '#7c6654']
    title_lines = title.split(' | ')
    heading = title_lines[0]+' | '+title_lines[1]
    subtitle = ' | '.join(title_lines[2:])
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1050" viewBox="0 0 1200 1050"><rect width="1200" height="1050" fill="white"/><style>text{{font-family:Arial,Microsoft YaHei,sans-serif;fill:#243142}} .axis{{stroke:#b9c3ce}}</style><text x="24" y="23" font-size="16">{escape(heading)}</text><text x="24" y="43" font-size="13">{escape(subtitle)}</text>']
    for i, (name, account) in enumerate(accounts.items()):
        x0, y0 = 70 + (i % 2)*600, 95 + (i//2)*320
        dates = [r['date'] for r in account['ledger']]
        values = series(account)
        if not values:
            pieces.append(f'<text x="{x0+140}" y="{y0+110}" font-size="16">无股票行业持仓</text>')
        finite = [float(v) for _, seq in values for v in seq if v is not None and np.isfinite(v)]
        lo, hi = (min(finite), max(finite)) if finite else (0., 1.)
        if hi == lo:
            lo -= .01; hi += .01
        pad = (hi-lo)*.05; lo -= pad; hi += pad
        pieces.append(f'<text x="{x0}" y="{y0-38}" font-size="13">{escape(name)}</text><path class="axis" fill="none" d="M{x0},{y0}v210h490"/><text x="{x0-58}" y="{y0+10}" font-size="11">{hi:.4g}</text><text x="{x0-58}" y="{y0+210}" font-size="11">{lo:.4g}</text>')
        for j, (label, seq) in enumerate(values):
            color = colors[j % len(colors)]
            pieces.append(f'<text x="{x0+j*100}" y="{y0-15}" font-size="10" style="fill:{color}">{escape(label)}</text>')
            commands = []; active = False
            for k, v in enumerate(seq):
                if v is None or not np.isfinite(v):
                    active = False; continue
                x = x0 + k*490/max(1, len(dates)-1)
                y = y0 + 210*(hi-float(v))/(hi-lo)
                commands.append(f'{"L" if active else "M"}{x:.2f},{y:.2f}'); active = True
            pieces.append(f'<path fill="none" stroke="{color}" stroke-width="1.6" d="{" ".join(commands)}"/>')
        if dates:
            pieces.append(f'<text x="{x0}" y="{y0+231}" font-size="11">{dates[0]}</text><text x="{x0+405}" y="{y0+231}" font-size="11">{dates[-1]}</text>')
    pieces.append('</svg>')
    path.write_text(''.join(pieces), encoding='utf-8')
    # PNG preview is the same figure/data, for viewers without an SVG renderer.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei') if n in available), 'DejaVu Sans')
    with plt.rc_context({'font.family': family, 'axes.unicode_minus': False}):
        fig, axes = plt.subplots(3, 2, figsize=(14, 11))
        fig.suptitle(heading+'\n'+subtitle, fontsize=12)
        for ax, (name, account) in zip(axes.flat, accounts.items()):
            dates = [r['date'] for r in account['ledger']]
            for label, seq in series(account):
                ax.plot(range(len(dates)), [np.nan if v is None else v for v in seq], label=label, linewidth=1)
            ax.set_title(name, fontsize=10)
            ax.set_xticks([0, len(dates)-1], [dates[0], dates[-1]], fontsize=8)
            ax.tick_params(axis='y', labelsize=8)
            ax.grid(alpha=.2)
            if ax.lines:
                ax.legend(fontsize=7, loc='best')
            else:
                ax.text(.5, .5, '无股票行业持仓', ha='center', va='center', transform=ax.transAxes)
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(path.with_suffix('.png'), dpi=130)
        plt.close(fig)


def build_report(run_root: Path, audit: dict) -> Path:
    """Only bound passed audits authorize performance. Output stays in report attempt."""
    root = Path(run_root).resolve()
    marker = _read(root/'run.json')
    # A blocked/failed upstream can be described, but never interpreted as a ledger.
    states = [_stage(root, s) for s in ('admit', 'signals', 'backtest', 'audit') if (root/s).exists()]
    if not states:
        raise ValueError('audit or blocked stage required')
    source_path, source = states[-1]
    report_paths = sorted((root/'report').glob('attempt-*/manifest.json'))
    if report_paths:
        pending = _read(report_paths[-1])
        if pending['status'] == 'running':
            dependencies = pending.get('dependencies', {})
            if len(dependencies) != 1:
                raise ValueError('one bound report source required')
            name, digest = next(iter(dependencies.items()))
            source_path = contained(root, name)
            if sha256(source_path) != digest:
                raise ValueError('report source changed')
            source = _read(source_path)
    complete = source.get('stage') == 'audit' and source.get('status') == 'completed'
    if complete:
        validate_manifest(root, source)
        bound_audit = _read(_bound(root, source, source_path.parent/'audits.json'))
        if not audit or audit != bound_audit or len(audit) != 6 or any(a.get('status') != 'passed' or a.get('metrics_audit') != 'passed' or a.get('audit_scope') != 'full_persisted_metrics' for a in audit.values()):
            raise ValueError('six matching passed bound audits required')
    elif source.get('status') not in ('blocked_evidence', 'failed'):
        raise ValueError('completed audit required')
    else:
        if audit:
            raise ValueError('audit cannot authorize incomplete account')
        for name, digest in source.get('outputs', {}).items():
            if sha256(contained(root, name)) != digest:
                raise ValueError('blocked artifact changed')
    # Existing report attempt is supplied by pipeline; direct calls are validation only.
    report_path, report_manifest = _stage(root, 'report')
    if report_manifest['status'] != 'running':
        raise ValueError('running report attempt required')
    dest = report_path.parent
    label = report_label(marker['mode'], complete, source.get('status') != 'blocked_evidence')
    if not complete and marker['mode'] == 'synthetic':
        label += '；账户未完成，仅故障诊断'
    summary = dict(status='completed' if complete else source['status'], label=label,
                   synthetic=marker['mode'] == 'synthetic', synthetic_accounts=0,
                   real_accounts=0, final_is_blind=False, promotion_allowed=False,
                   provenance={str(source_path.relative_to(root)): sha256(source_path)})
    if not complete:
        summary.update(gaps=source.get('gaps', []), diagnostics=source.get('diagnostics', {}), error=source.get('error'))
        atomic_json(dest/'report-summary.json', summary)
        (dest/'report.md').write_text('# ETF行业轮动状态报告\n\n'+label+'\n\n真实完整账户：0。未生成绩效表或图。\n\n```json\n'+json.dumps(summary, ensure_ascii=False, indent=2)+'\n```\n', encoding='utf-8')
        return dest/'report.md'

    # Resolve each table through the audited dependency chain, never by loose glob.
    def dependency(manifest, stage):
        hits = [(contained(root, n), h) for n, h in manifest.get('dependencies', {}).items() if _read(contained(root, n)).get('stage') == stage]
        if len(hits) != 1:
            raise ValueError('unique bound ' + stage + ' required')
        path, digest = hits[0]
        if sha256(path) != digest:
            raise ValueError('dependency changed')
        return path, _read(path)
    bp, back = dependency(source, 'backtest')
    sp, signals = dependency(back, 'signals')
    ap, admit = dependency(signals, 'admit')
    def frame(path, manifest):
        return pl.read_parquet(_bound(root, manifest, path)).to_dicts()
    names = _read(_bound(root, back, bp.parent/'accounts.json'))
    if len(set(names)) != 6 or set(names) != set(audit):
        raise ValueError('six audited accounts required')
    accounts = {}; metrics = []
    for name in names:
        account = _read(_bound(root, back, bp.parent/name/'account.json'))
        inputs = _read(_bound(root, back, bp.parent/name/'audit-inputs.json'))
        if account.get('failure') or [r['date'] for r in account['ledger']] != inputs['days']:
            raise ValueError('incomplete account')
        accounts[name] = account
        metrics.extend(dict(account=name, **r) for r in frame(bp.parent/name/'metrics.parquet', back))
    admission = _read(_bound(root, admit, ap.parent/'admission.json'))
    if admission['blocked']:
        raise ValueError('admission blocked')
    context = _read(_bound(root, admit, ap.parent/'context.json'))
    tables = dest/'tables'; tables.mkdir()
    plots = dest/'plots'; plots.mkdir()
    _table(tables, '01-evidence.csv', [dict(kind=k, passed=v, label=label) for k, v in admission['checks'].items()]+[dict(kind='evidence_record', record=r, label=label) for r in context['evidence']])
    _table(tables, '02-coverage.csv', [dict(label=label, **r) for r in frame(sp.parent/'eligible.parquet', signals)]+[dict(label=label, kind='admission_exclusion', **r) for r in admission['exclusions']])
    arms = sorted({n.split('__cost_')[0] for n in names})
    _table(tables, '03-members-proxies.csv', [dict(kind='member', label=label, **r) for r in frame(sp.parent/'members.parquet', signals)]+[dict(kind='proxy_allocation', label=label, **r) for arm in arms for r in frame(sp.parent/f'allocation-{arm}.parquet', signals)])
    _table(tables, '04-exposures.csv', [dict(account=n, label=label, **r) for n, a in accounts.items() for r in a['ledger']])
    _table(tables, '05-metrics.csv', [dict(label=label, **r) for r in metrics])
    _table(tables, '06-trades-fees.csv', [dict(account=n, label=label, kind=k, **r) for n, a in accounts.items() for k in ('orders', 'fills') for r in a[k]])
    _table(tables, '07-missing-rejections.csv', [dict(account=n, label=label, kind=k, **r) for n, a in accounts.items() for k in ('diagnostics', 'stale_valuations') for r in a[k]])
    _table(tables, '08-identities.csv', [dict(stage=m['stage'], manifest=str(p.relative_to(root)), sha256=sha256(p), identity=m['identity'], implementation=m['implementation'], inputs=m['inputs'], versions=m['versions'], label=label) for p, m in ((ap, admit), (sp, signals), (bp, back), (source_path, source))])
    def nav(a):
        return np.array([float(r['nav'])/1_000_000 for r in a['ledger']])
    def rolling(a):
        values = nav(a); returns = values/np.r_[1., values[:-1]]-1
        return [('vol60', [None if i < 59 else float(np.std(returns[i-59:i+1], ddof=1)*np.sqrt(252)) for i in range(len(values))])]
    def groups(a):
        keys = sorted({r['group_id'] for r in a['positions'] if r.get('asset_type') == 'equity' and r.get('group_id') is not None})
        return [(k, [float(r['actual_groups'].get(k, 0)) for r in a['ledger']]) for k in keys]
    common = label+' | 买卖各5/10bp | '+str(signals.get('scope', marker['mode']))
    for name, title, series in (
        ('01-nav.svg', '累计净值（初始=1）', lambda a: [('NAV', nav(a))]),
        ('02-drawdown.svg', '回撤（含初始资金）', lambda a: [('drawdown', nav(a)/np.maximum.accumulate(np.r_[1., nav(a)])[1:]-1)]),
        ('03-exposure.svg', '实际股票 / 国债 / 现金暴露', lambda a: [(label, [float(r['actual_'+k]) for r in a['ledger']]) for k, label in (('equity', '股票'), ('treasury', '国债'), ('cash', '现金'))]),
        ('04-rolling-vol.svg', '滚动60日年化波动（样本不足留空）', rolling),
        ('05-industry-weights.svg', '实际行业权重', groups)):
        _chart(plots/name, title+' | '+common, accounts, series)
    summary['synthetic_accounts' if summary['synthetic'] else 'real_accounts'] = 6
    summary.update(tables=8, plots=5, account_names=names, scope=signals.get('scope'),
                   limitations=['研究单位与固定费用假设；非真实份额交易认证', '行业重复ETF未按指数去重，隐含成员权重；行业信号不等于代理收益', '同日同费用比较；夏普差异包含仓位作用，不能认定alpha提升', '缺行仅过去价格估值，不交易、不用于信号；2024后评价非盲且不得调参'])
    atomic_json(dest/'report-summary.json', summary)
    (dest/'report.md').write_text('# ETF行业轮动策略报告\n\n'+label+'\n\n'+f"完整合成账户：{summary['synthetic_accounts']}；真实账户：{summary['real_accounts']}。主指标为扣费后夏普，仅作同日同成本对照。\n\n"+'\n'.join('- '+x for x in summary['limitations'])+'\n\n'+ '\n'.join(f'- [表 {p.name}](tables/{p.name})' for p in sorted(tables.glob('*.csv')))+'\n\n'+'\n\n'.join(f'![{p.stem}](plots/{p.name})' for p in sorted(plots.glob('*.svg')))+'\n', encoding='utf-8')
    return dest/'report.md'
