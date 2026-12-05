"""Strict 50% target turnover with a reduce-only legacy treasury bucket."""
import argparse
import csv
import gc
from pathlib import Path
from datetime import datetime

import numpy as np
import psutil

from run_hmm_cvar_stock_mapping import (
    REPO, BEGIN, END, CORRECTED, JointMarket, MappedHMM, _inputs, _evaluate,
    read, save_json, digest, status, verify_files, validate_market_sources,
    mapping_evidence, compare, audit_account,
)
from run_hmm_mapping_sweep import seal
from cvar_portfolio.multiasset_ppo.report_baselines import HMMJointEnvironment

CONFIG = REPO/'configs/hmm-bond-transition.json'


class TransitionHMM(MappedHMM):
    retain_old_bonds = True
    strict_turnover = True


def enrich(folder, account):
    import json
    steps = [json.loads(s) for s in (folder/'decisions.jsonl').open(encoding='utf-8')]
    target = [d['target']['certificate']['target_turnover'] for d in steps]
    retained = [d['target']['certificate'].get('retained_bond_weight', 0.) for d in steps]
    account.update(max_target_turnover=max(target), mean_target_turnover=float(np.mean(target)),
        retained_bond_decisions=sum(v>2e-6 for v in retained),
        mean_retained_bond_target=float(np.mean(retained)), max_retained_bond_target=max(retained))
    return account


def report(output, results, outcomes, config):
    lines = ['# 国债持仓过渡与50%换手约束实验', '', '2026-11-27 · 2024-01-02 至 2026-09-30 · 666日、142次周度调仓', '',
        '在原两步优化中加入“落选国债只减不加”持仓桶：当期入选国债依然等权；落选旧债按当期实际持仓比例组成独立桶，其总权重不得超过调仓前权重。所有类别和股票桶仍共同受原CVaR预算、50%目标半双边换手及单股上限约束。不再放松换手，不预先承诺所有参数都可行。', '',
        '保持前一日信息截止、原股票和国债评分、黄金、每边5bp、100万元起始资金、原风险情景与预算。国债整体不再全体等权，而是“当期入选等权＋落选旧债按持仓比例保留”。旧债没有强制退出期限，也没有新增清仓惩罚，可能跨多期保留。本轮属于持仓过渡规则实验，不是只改映射参数的实验。', '',
        '目标换手定义为含现金的目标与调仓前权重之差的半L1范数。实际成交价格变化、未成交和现金流仍由原执行层处理；这里的50%约束不是对下一日实际成交金额占净值作无条件保证。', '',
        '## 全期结果', '', '| 方案 | 状态 | 年化收益 | 夏普 | 日CVaR95 | 最大回撤幅度 | 股票仓位 | 最大目标换手 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    flat = []
    for name, a in results.items():
        r = a['full']
        label = name
        lines.append(f"| {label} | 完成 | {r['annual_return']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['average_categories'][0]:.2%} | {a['max_target_turnover']:.6%} |")
        for period, row in {'full':r, **a['annual']}.items():
            f = dict(account=name, period=period, **row)
            for field in ('average_categories', 'category_min', 'category_max'):
                f.update({f'{field}_{asset}': v for asset,v in zip(('stock','bond','gold','cash'), f.pop(field))})
            flat.append(f)
    for name, v in outcomes.items():
        if v['status'] != 'completed':
            lines.append(f'| {name} | 停止，见失败记录 | — | — | — | — | — | — |')
    lines += ['', 'old_hmm 为修改前求解器的旧规则复跑，old_m80_65_50 为已冻结旧规则低仓位参照；以 transition_ 开头的账户采用新过渡规则。映射数字分别对应低风险、正常、压力状态。失败组不使用截断绩效参与排名。', '',
        '## 换手、成本与风险复核', '', '| 方案 | 平均目标换手 | 年化半双边成交换手 | 费用/元 | 目标超限 | 成交后超限 | 日终超限 | 保留旧债的决策数 | 平均旧债目标仓位 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,a in results.items():
        r=a['full']
        lines.append(f"| {name} | {a['mean_target_turnover']:.2%} | {r['annual_half_turnover']:.2f} | {r['fees']:,.2f} | {a['target_breaches']} | {a['execution_breaches']} | {r['risk_breach_days']} | {a['retained_bond_decisions']} | {a['mean_retained_bond_target']:.2%} |")
    lines += ['', '## 分年表现', '', '2026年仅覆盖1—9月；账户跨年连续，分年回撤在年初重新起算。', '',
        '| 方案 | 年份 | 区间收益 | 夏普 | 日CVaR95 | 最大回撤幅度 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for name,a in results.items():
        for year,r in a['annual'].items():
            lines.append(f"| {name} | {year} | {r['cumulative_return']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} |")
    lines += ['', '## 验证', '', '按修改前SHA恢复原求解器后，其默认模式与新增开关关闭后的完整账本和决策逐字节一致。当前默认模式与早期冻结HMM指标有约0.000095个百分点的年化收益差异，已证明该差异在本轮修改前的求解器中同样存在，本轮使用同引擎复跑作为原HMM主参照。前两次严格对照冻结值而暂停的目录保留。新账户逐次复核共同信号日、预算和当期国债入选集合；入选债等权、旧债目标不增加、旧债订单无买入、风险预算与50%目标换手均独立检查，并从数量、费用和现金流重算账户。代码、配置及来源哈希封存。已查看历史上的研究实验，不自动晋升或修改最终报告。']
    save_json(output/'comparison.json', dict(status='audited_research_unverified', accounts=results,
        outcomes=outcomes, protocol=config))
    with (output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    config=read(CONFIG)
    baseline=REPO/config['baseline_run']
    old_low=REPO/config['previous_run']
    assert config['evaluation_dates']==[BEGIN,END] and config['target_turnover_cap']==.5
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,
        disk_gib=psutil.disk_usage(str(REPO)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['disk_gib']<3:
        raise RuntimeError('RESOURCE_BLOCKED: disk below 3 GiB')
    status(output,'verify_sources')
    verified=dict(original=verify_files(baseline), low=verify_files(old_low/'m80_65_50'))
    prior_code=read(old_low/'code.json')
    changed={'src/cvar_portfolio/multiasset_ppo/allocation.py',
        'src/cvar_portfolio/multiasset_ppo/joint_environment.py',
        'src/cvar_portfolio/multiasset_ppo/joint_run.py', 'scripts/report_joint_bond_selection.py'}
    for name,sha in prior_code.items():
        if name not in changed:
            assert digest(REPO/name)==sha,name
    paths=set(prior_code)|{CONFIG.relative_to(REPO).as_posix(),Path(__file__).resolve().relative_to(REPO).as_posix(),
                           'tests/unit/test_bond_transition.py'}
    code={name:digest(REPO/name) for name in sorted(paths)}
    save_json(output/'code.json',code)
    # Preserve the full current source for subsequent replay, not just hashes.
    for name in code:
        snapshot=output/'source'/name
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes((REPO/name).read_bytes())
    save_json(output/'protocol.json',dict(**config, verified_files=verified,
        prior_code=prior_code, changed_paths=sorted(changed)))
    assert validate_market_sources()==read(baseline/'market-source-check.json')
    base,bonds,gold,inputs=_inputs(CORRECTED,REPO.parent/'数据/02_国债资产.zip',
                                  REPO.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(baseline/'inputs.json')==read(old_low/'inputs.json')
    assert bonds.selection_evidence=={int(k):v for k,v in read(baseline/'bond-selection.json').items()}
    save_json(output/'inputs.json',inputs)
    market=JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    common=read(REPO/'configs/hmm-cvar-stock-mapping.json')
    status(output,'verify_exact_pre_post_change_regression')
    regression_source=REPO/'artifacts/joint-ppo/hmm-transition-engine-equivalence-v1'
    verify_files(regression_source)
    equivalence=read(regression_source/'equivalence.json')
    assert equivalence['status']=='exact_pre_post_change_replay' and equivalence['ledger_and_decisions_identical']
    assert equivalence['current_allocator_sha256']==digest(REPO/'src/cvar_portfolio/multiasset_ppo/allocation.py')
    regression=equivalence['metrics']
    save_json(output/'regression.json',dict(status='passed_exact_pre_post_change',
        source=str(regression_source),manifest_sha256=digest(regression_source/'complete.json'),
        historical_frozen_delta=equivalence['frozen_baseline_delta_annual_return'],metrics=regression))
    old_report=read(old_low/'comparison.json')['accounts']
    reg_audit,reg_rows,reg_steps=audit_account(regression_source/'original_mode',regression)
    from report_three_methods import extra_metrics
    for period, values in {'full':reg_audit['full'],**reg_audit['annual']}.items():
        selected=reg_rows if period=='full' else [r for r in reg_rows if r['date']//10000==int(period)]
        extra_metrics(selected,values)
        values['execution_breaches']=sum(d['execution_excess']>2e-6 for d in reg_steps if period=='full' or d['order']['execution_date']//10000==int(period))
    results={'old_hmm':enrich(regression_source/'original_mode',reg_audit),
             'old_m80_65_50':enrich(old_low/'m80_65_50/mapped',old_report['m80_65_50'])}
    outcomes={}
    for name,anchors in config['matrix'].items():
        folder=output/name; folder.mkdir()
        protocol=dict(common,candidate_anchors=anchors,transition=config['transition'])
        save_json(folder/'protocol.json',protocol)
        status(output,'evaluate_transition',arm=name,completed=len(outcomes),total=len(config['matrix']))
        try:
            evidence=mapping_evidence(market,baseline,protocol)
            save_json(folder/'mapping-evidence.json',evidence)
            def environment(*args,**kwargs):
                return TransitionHMM(*args,anchors=anchors,red_cap=.75,**kwargs)
            metrics=_evaluate(market,folder/'mapped',environment_type=environment)
            save_json(folder/'metrics.json',dict(mapped=metrics))
            pair=compare(folder,baseline,metrics,evidence)
            # The comparison helper audits economics; explicitly label the structural change.
            pair_file=read(folder/'comparison.json')
            pair_file['change']=config['transition']
            save_json(folder/'comparison.json',pair_file)
            results['transition_'+name]=enrich(folder/'mapped',pair['mapped'])
            outcomes[name]=dict(status='completed',anchors=anchors)
            seal(folder)
            status(output,'arm_completed',arm=name,sharpe=metrics['full']['sharpe'],
                   max_target_turnover=results['transition_'+name]['max_target_turnover'])
        except Exception as exc:
            outcomes[name]=dict(status='failed',anchors=anchors,reason=repr(exc))
            save_json(folder/'failed.json',outcomes[name])
            status(output,'arm_failed',arm=name,reason=repr(exc))
        gc.collect()
    report(output,results,outcomes,config)
    for name,sha in code.items():
        assert digest(REPO/name)==sha,name
    save_json(output/'outcomes.json',outcomes)
    status(output,'finished_all_attempts',completed=sum(v['status']=='completed' for v in outcomes.values()),total=len(outcomes))
    seal(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output=parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    try:
        run(output)
    except Exception as exc:
        save_json(output/'failed.json',dict(reason=repr(exc),local_time=datetime.now().isoformat()))
        raise
