"""One annual wide-PPO experiment: change only the HMM probability inputs."""
import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import gc
import time
import numpy as np
import pandas as pd

from run_ppo_capacity_comparison import resource_info
from run_treasury_reference import (
    REPO, BEGIN, END, HISTORY_START, YEARS, CORRECTED, JointMarket, JointEnvironment,
    PPOConfig, _inputs, _evaluate, calendar, train_ppo, load_checkpoint, read,
    save_json, digest, status, validate_market_sources)
from report_joint_bond_selection import audit_account, verify_files
from report_three_methods import extra_metrics
from run_hmm_mapping_sweep import seal
from cvar_portfolio.multiasset_ppo.five_state_ppo import FiveStatePPOEnvironment, load_states

CONFIG=REPO/'configs/ppo-five-state-observation.json'


def compare(output, baseline, protocol):
    accounts, monthly, daily, decisions = {}, {}, {}, {}
    for name,folder,expected in (
        ('three_state', output/'three_state_replay', read(output/'baseline-replay-metrics.json')),
        ('five_state', output/'ppo_cvar', read(output/'metrics.json')['ppo_cvar'])):
        result, rows, steps = audit_account(folder, expected)
        monthly[name]=extra_metrics(rows,result['full'])
        for year,values in result['annual'].items():
            extra_metrics([r for r in rows if r['date']//10000==int(year)], values)
        result['mean_proposal']=np.mean([s['proposal'] for s in steps],axis=0).tolist()
        for s in steps:
            c=s['target']['certificate']
            assert c['controlled'] and c['turnover_cap']==.5 and not c['turnover_relaxed']
            assert c['target_turnover']<=.5+2e-6
        assert result['target_breaches']==0
        accounts[name],daily[name],decisions[name]=result,rows,steps
    a,b=daily.values()
    assert [r['date'] for r in a]==[r['date'] for r in b]
    np.testing.assert_allclose([r['budget'] for r in a],[r['budget'] for r in b],rtol=0,atol=1e-12)
    for a,b in zip(*decisions.values(),strict=True):
        assert (a['cutoff'],a['signal_date'],a['order']['execution_date'],a['bond_basket'])==(
            b['cutoff'],b['signal_date'],b['order']['execution_date'],b['bond_basket'])
        np.testing.assert_allclose(a['target']['certificate']['budget'],b['target']['certificate']['budget'],rtol=0,atol=1e-12)
    save_json(output/'comparison.json',dict(accounts=accounts,monthly_returns=monthly,
        protocol=protocol,baseline_manifest_sha256=digest(baseline/'complete.json'),
        common_dates=True,common_reference_budgets=True,common_bond_rule=True,
        status='audited_research_unverified'))
    records=[]
    lines=['# 加宽PPO：三状态与五状态输入对照','',
        '2024-01-02至2026-09-30，共666日、142次周度决策。只替换HMM概率输入，原三状态风险参照、国债持仓规则、5bp费用及训练超参数保持。', '',
        '| 输入 | 年化收益 | 夏普 | 日CVaR95 | 最大回撤幅度 | 平均股票仓位 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,a in accounts.items():
        r=a['full']
        lines.append(f"| {name} | {r['annual_return']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['average_categories'][0]:.2%} |")
        for period,r in {'full':r,**a['annual']}.items():
            records.append(dict(model=name,period=period,**{k:v for k,v in r.items() if np.isscalar(v)},average_stock_weight=r['average_categories'][0]))
    lines+=['','三状态对照为冻结模型在同一当前引擎的回放；与历史报告指标的差异另见baseline-replay-audit.json。五状态模型按固定年度边界重新训练，HMM概率按前一交易日取值，标准化只使用训练轨迹。','',
        '这是单种子、已查看历史上的输入敏感性研究，不自动替换报告模型。分年全精度结果见comparison.json及comparison.csv。']
    pd.DataFrame(records).to_csv(output/'comparison.csv',index=False,encoding='utf-8-sig')
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output, wait_for_memory=False):
    experiment=read(CONFIG)
    baseline=REPO/experiment['baseline']
    original=REPO/experiment['original_protocol']
    hmm=REPO/experiment['hmm_source']
    status(output,'verify_frozen_sources')
    verified={p.name:verify_files(p) for p in (baseline,original,hmm)}
    old_code=read(baseline/'code.json')
    # Later optional transition support defaults off for both PPO accounts.
    allowed={'src/cvar_portfolio/multiasset_ppo/allocation.py',
             'src/cvar_portfolio/multiasset_ppo/joint_environment.py',
             'src/cvar_portfolio/multiasset_ppo/joint_run.py',
             'scripts/report_joint_bond_selection.py'}
    for name,sha in old_code.items():
        if name not in allowed:assert digest(REPO/name)==sha,name
    equivalence=REPO/'artifacts/joint-ppo/hmm-transition-engine-equivalence-v1'
    verify_files(equivalence)
    assert read(equivalence/'equivalence.json')['current_allocator_sha256']==digest(REPO/'src/cvar_portfolio/multiasset_ppo/allocation.py')
    extra={'scripts/run_ppo_five_state.py','configs/ppo-five-state-observation.json',
           'src/cvar_portfolio/multiasset_ppo/five_state_ppo.py',
           'src/cvar_portfolio/multiasset_ppo/five_state_hmm.py','tests/unit/test_five_state_ppo.py',
           'scripts/run_hmm_mapping_sweep.py','scripts/run_ppo_capacity_comparison.py'}
    code={name:digest(REPO/name) for name in sorted(set(old_code)|extra)}
    save_json(output/'code.json',code)
    for name in code:
        p=output/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((REPO/name).read_bytes())
    bindings=read(original/'annual-boundaries.json')
    saved_config=read(baseline/'policy-2024/config.json')
    config=PPOConfig(**{k:saved_config[k] for k in asdict(PPOConfig())})
    assert config.seed==42 and config.episodes==20 and (config.hidden_width_1,config.hidden_width_2)==(128,64)
    assert experiment['history_start']==HISTORY_START and experiment['evaluation']==[BEGIN,END]
    assert experiment['years']==list(YEARS)
    protocol=dict(experiment=experiment,training=asdict(config),annual_boundaries=bindings,
        verified_source_files=verified,source_manifests={p.name:digest(p/'complete.json') for p in (baseline,original,hmm)},
        original_engine_sha256=old_code,current_engine_sha256=code)
    save_json(output/'protocol.json',protocol)
    save_json(output/'annual-boundaries.json',bindings)
    states=load_states(hmm/'five_states.csv')
    save_json(output/'hmm-input.json',dict(path=str(hmm/'five_states.csv'),sha256=digest(hmm/'five_states.csv'),
        rows=len(states),first=int(states.index[0]),last=int(states.index[-1])))
    sources=validate_market_sources()
    assert sources==read(original/'market-source-check.json')
    save_json(output/'market-source-check.json',sources)
    while True:
        resources=resource_info();save_json(output/'resources.json',resources)
        if resources['free_disk_gib']<experiment['minimum_free_disk_gib']:
            raise RuntimeError('RESOURCE_BLOCKED: free disk below 3 GiB')
        if resources['available_memory_gib']>=experiment['minimum_available_memory_gib']:break
        status(output,'waiting_memory',required_gib=5.,**resources)
        if not wait_for_memory:raise RuntimeError('RESOURCE_BLOCKED: available memory below 5 GiB')
        time.sleep(30)
    status(output,'load_frozen_inputs',**resources)
    base,bonds,gold,inputs=_inputs(CORRECTED,REPO.parent/'数据/02_国债资产.zip',REPO.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(baseline/'inputs.json')==read(original/'inputs.json')
    assert bonds.selection_evidence=={int(k):v for k,v in read(original/'bond-selection.json').items()}
    save_json(output/'inputs.json',inputs)
    market=JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    def environment(*args,**kwargs):return FiveStatePPOEnvironment(*args,five_states=states,**kwargs)
    signals,_=calendar(market.dates,BEGIN,END,market.ready)
    check_dates=[]
    for year in YEARS:
        binding=bindings[str(year)]
        first=next(i for i in signals if market.dates[i+1]//10000==year)
        assert int(market.dates[first-1])==binding['last_training_date']
        assert int(market.dates[first])==binding['first_signal']
        old=JointEnvironment(market,HISTORY_START,binding['last_training_date'],True)
        new=environment(market,HISTORY_START,binding['last_training_date'],True)
        a,b=old.reset(),new.reset()
        assert a.shape==(62,) and b.shape==(64,)
        np.testing.assert_array_equal(a[:36],b[:36]);np.testing.assert_array_equal(a[39:],b[41:])
        assert len(new.signals)==binding['training_decisions']
        for day in np.r_[new.signals,signals]:
            cutoff=int(market.dates[day-1]);r=states.loc[cutoff]
            assert int(r.fit_cutoff)<cutoff<int(market.dates[day])
            check_dates.append(cutoff)
        del old,new
    save_json(output/'observation-audit.json',dict(status='passed',dimensions=[62,64],unchanged_prefix=36,
        unchanged_suffix=23,unique_signal_cutoffs=len(set(check_dates)),five_probability_indices=[36,37,38,39,40],
        common_risk_context_untouched=True))
    status(output,'replay_frozen_three_state_baseline',**resource_info())
    policies={}
    for year in YEARS:
        policy,norm,opt,payload=load_checkpoint(baseline/f'policy-{year}/checkpoint-20.pt',restore_rng=False)
        assert policy.observation_dim==62
        policies[year]=(policy.eval(),norm)
        del opt,payload
    replay=_evaluate(market,output/'three_state_replay',policies)
    save_json(output/'baseline-replay-metrics.json',replay)
    frozen=read(baseline/'metrics.json')['ppo_cvar']
    delta={k:replay['full'][k]-frozen['full'][k] for k in ('annual_return','sharpe','cvar95','maximum_drawdown')}
    assert all(abs(d)<=experiment['same_engine_replay_metric_absolute_tolerance'] for d in delta.values()),delta
    save_json(output/'baseline-replay-audit.json',dict(status='passed',metric_delta=delta,
        tolerance=experiment['same_engine_replay_metric_absolute_tolerance'],
        ledger_identical=digest(output/'three_state_replay/ledger.jsonl')==digest(baseline/'ppo_cvar/ledger.jsonl')))
    del policies;gc.collect()
    policies={}
    for year in YEARS:
        binding=bindings[str(year)]
        env=environment(market,HISTORY_START,binding['last_training_date'],True)
        assert len(env.signals)==binding['training_decisions']
        folder=output/f'policy-{year}'
        status(output,'train_five_state_ppo',year=year,episodes=20,**resource_info())
        result=train_ppo(env,folder,config=config)
        del result
        checkpoint=folder/'checkpoint-20.pt'
        policy,norm,opt,payload=load_checkpoint(checkpoint,restore_rng=False)
        assert policy.observation_dim==64 and payload['completed_episodes']==20
        assert sum(p.numel() for p in policy.parameters())==33415
        save_json(folder/'complete.json',dict(**binding,checkpoint_sha256=digest(checkpoint),
            observation_dim=64,parameters=33415,hidden_widths=[128,64],hmm_input_sha256=digest(hmm/'five_states.csv'),
            risk_reference='treasury_q5',risk_reference_states=3))
        policies[year]=(policy.eval(),norm)
        del env,payload,opt;gc.collect()
    status(output,'evaluate_five_state_ppo',**resource_info())
    metrics=_evaluate(market,output/'ppo_cvar',policies,environment_type=environment)
    save_json(output/'metrics.json',dict(ppo_cvar=metrics))
    del market,base,bonds,gold,policies;gc.collect()
    status(output,'audit_and_compare')
    compare(output,baseline,protocol)
    for name,sha in code.items():assert digest(REPO/name)==sha,name
    status(output,'completed_research_unverified')
    seal(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wait-for-memory',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:run(args.output,args.wait_for_memory)
    except Exception as exc:
        save_json(args.output/'failed.json',dict(status='failed',reason=repr(exc),local_time=datetime.now().isoformat()))
        raise
