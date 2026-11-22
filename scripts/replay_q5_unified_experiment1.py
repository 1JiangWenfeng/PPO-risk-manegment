"""实验1：冻结原评分，四项口径全部对齐的独立复跑；不是成本单因素实验。"""
import argparse
import os
from pathlib import Path
import traceback

from cvar_portfolio.etf.artifacts import sha256
from cvar_portfolio.q5_four_bucket.cli import capacity, verify_inventory
from cvar_portfolio.q5_four_bucket.data import (
    CONFIG, Inputs, bind, identity, read, require, safe_child, write,
)


REFERENCE = Path('D:/AI风险管理/q5-stock-bond-gold/simple-four-bucket-v1')
OUTPUT = Path('D:/AI风险管理/q5-stock-bond-gold/experiment1-unified-v1')
MARKER_SHA = '248c261648822efdbd2ca1af2f48a26cd9e0af5d73a5e10b6adb4bdee01d3aff'


def frozen_identity(cfg, reference):
    value = identity(cfg)
    # 生产运行时、冻结配置和环境必须仍与原完成态一致。
    for key in ('files', 'python', 'executable', 'packages'):
        require(value[key] == reference['identity'][key], 'original frozen runtime changed: '+key)
    value['experiment_runner'] = sha256(Path(__file__).resolve())
    value['reference_report_sha256'] = MARKER_SHA
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'run', 'audit', 'report'))
    phase = parser.parse_args().phase
    require(sha256(REFERENCE/'report.done.json') == MARKER_SHA, 'reference marker changed')
    reference = read(REFERENCE/'report.done.json')
    original = read(CONFIG)
    require(original == reference['identity']['config'], 'frozen reference configuration changed')
    require(original['output'] == REFERENCE.as_posix(), 'unexpected reference output')
    cfg = {**original, 'output': OUTPUT.as_posix()}
    require({k:v for k,v in cfg.items() if k != 'output'} ==
            {k:v for k,v in original.items() if k != 'output'}, 'scientific protocol differs')
    safe_child(OUTPUT.parent, OUTPUT.name)
    if phase == 'check':
        OUTPUT.mkdir(exist_ok=False)
    else:
        require(OUTPUT.is_dir() and not (OUTPUT/'failure.json').exists(), 'missing or failed run')
    require(not (OUTPUT/f'{phase}.done.json').exists(), 'completed phase is immutable')
    try:
        write(OUTPUT/f'{phase}.claim.json', {'pid':os.getpid()})
        current = frozen_identity(cfg, reference)
        previous = {'run':'check', 'audit':'run', 'report':'audit'}.get(phase)
        if previous:
            prior = read(OUTPUT/f'{previous}.done.json')
            require(prior['pid'] != os.getpid() and prior['identity'] == current,
                    'separate process and unchanged identity required')
            verify_inventory(OUTPUT, prior)
            gate = read(OUTPUT/'check.done.json')
            verify_inventory(OUTPUT, gate)
            require(gate['result'] == dict(passed=True, days=666, targets=1332), 'complete gate required')
        sources, regime = bind(cfg['source_root'], cfg['source_manifest_sha256'])
        if previous:
            require(sources == read(OUTPUT/'sources.json'), 'bound source changed')
        else:
            write(OUTPUT/'sources.json', sources)
            write(OUTPUT/'identity.json', current)
            write(OUTPUT/'experiment.json', dict(
                name='experiment1-all-four-conventions-unified',
                scientific_change_vs_current_simple='none; independent replay only',
                changes_vs_original=['stock fee 10bp to 5bp', 'CBA00621 to 511010.SH',
                                     'inverse-vol allocation with HMM stock cap',
                                     'add 518880.SH and fixed 2023 CVaR budget'],
                retrained_alpha=False, reused_bound_historical_signals=True,
                cost_only_effect_identified=False, reference=str(REFERENCE),
                reference_report_sha256=MARKER_SHA))
        inputs = Inputs(cfg['source_root'], cfg, regime)
        write(OUTPUT/f'{phase}.resources.json', capacity(inputs, OUTPUT))
        if phase == 'check':
            from cvar_portfolio.q5_four_bucket.engine import check_targets
            result = check_targets(inputs, OUTPUT, cfg)
            files = ['gate.jsonl', 'sources.json', 'identity.json', 'experiment.json']
        elif phase == 'run':
            from cvar_portfolio.q5_four_bucket.engine import run_accounts
            result = run_accounts(inputs, OUTPUT, cfg)
            files = ['N0.jsonl', 'C1.jsonl', 'check.done.json', 'gate.jsonl', 'sources.json', 'identity.json']
        elif phase == 'audit':
            from cvar_portfolio.q5_four_bucket.audit import audit_accounts
            result = audit_accounts(inputs, OUTPUT, cfg)
            write(OUTPUT/'audit.json', result)
            files = ['audit.json', 'run.done.json', 'N0.jsonl', 'C1.jsonl', 'gate.jsonl', 'sources.json', 'identity.json']
        else:
            from cvar_portfolio.q5_four_bucket.report import build_report
            result = build_report(OUTPUT, cfg)
            for name in ('metrics.json', 'N0.jsonl', 'C1.jsonl'):
                require(sha256(REFERENCE/name) == reference['files'][name], 'reference result changed')
                require(sha256(OUTPUT/name) == reference['files'][name], 'replay differs from reference: '+name)
            write(OUTPUT/'equivalence.json', dict(passed=True, identical_files=['metrics.json', 'N0.jsonl', 'C1.jsonl'],
                                                 reference=str(REFERENCE), new_run=str(OUTPUT),
                                                 nonblind=True, data_certified=False, alpha_retrained=False))
            files = ['metrics.json', 'report.md', 'nav-drawdown.png', 'equivalence.json',
                     'audit.done.json', 'audit.json', 'N0.jsonl', 'C1.jsonl']
        final_sources, _ = bind(cfg['source_root'], cfg['source_manifest_sha256'])
        require(sources == final_sources and current == frozen_identity(cfg, reference), 'in-flight identity change')
        files.append(f'{phase}.resources.json')
        write(OUTPUT/f'{phase}.done.json', dict(pid=os.getpid(), identity=current, result=result,
                                               files={name:sha256(OUTPUT/name) for name in files}))
        print(phase+': passed', flush=True)
    except BaseException as error:
        if not (OUTPUT/'failure.json').exists():
            write(OUTPUT/'failure.json', dict(phase=phase, error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
