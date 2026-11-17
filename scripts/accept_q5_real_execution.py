"""真实执行准入验收：只读源表、国债和既有回放；证据缺失时禁止候选执行。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from q5_execution.acceptance import audit_daily_ledger, audit_risk_register, is_conflicting_q5_process
from q5_execution.admission import require_admission
from audit_q5_data_admission import scan_stocks, audit_forward, digest, dump
from audit_q5_source_history import run as audit_treasury_history


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        cfg_path = ROOT/'configs/q5-data-admission.json'
        repair_path = ROOT/'configs/q5-execution-repair.json'
        source_path = ROOT/'configs/q5-source-evidence.json'
        cfg = json.loads(cfg_path.read_text(encoding='utf8'))
        repair = json.loads(repair_path.read_text(encoding='utf8'))
        source = json.loads(source_path.read_text(encoding='utf8'))
        if cfg['real_data_enabled'] or repair['real_data_enabled'] or cfg['business_evidence'] is not None or repair['calibration_evidence'] is not None:
            raise ValueError('Evidence changed: this bounded audit cannot approve new business/calibration claims')
        available = psutil.virtual_memory().available / 2**30
        if available < 1.:
            raise RuntimeError('Insufficient memory for bounded read-only scan')
        own_process_ids = {os.getpid(),*[p.pid for p in psutil.Process().parents()]}
        for process in psutil.process_iter(['pid','name','cmdline']):
            if is_conflicting_q5_process(process.info,own_process_ids):
                raise RuntimeError(f'Existing Q5 audit/replay process {process.pid}; no duplicate start')
        bundle = ROOT/cfg['bundle']; frozen = ROOT/cfg['frozen_run']
        strategy = json.loads((bundle/'configs/strategy.json').read_text(encoding='utf8'))
        original_manifest = json.loads((frozen.parent/'result_manifest.json').read_text(encoding='utf8'))
        bundle_manifest = json.loads((bundle/'configs/files.sha256.json').read_text(encoding='utf8'))
        for base, manifest in [(frozen.parent,original_manifest),(bundle,bundle_manifest)]:
            for name, sha in manifest.items():
                if digest(base/name) != sha: raise ValueError('frozen evidence hash mismatch: '+name)
        history_old = ROOT/source['treasury']['normalized_history']
        source_dir = ROOT/source['artifact_root']
        source_summary = history_old.parent/'summary.json'
        if digest(source_summary) != source['treasury']['history_summary_sha256']:
            raise ValueError('source history summary hash mismatch')
        if digest(source_dir/'official_code_mapping.download') != source['treasury']['official_code_mapping_sha256']:
            raise ValueError('official code mapping hash mismatch')
        files = [cfg_path, repair_path, source_path, ROOT/'configs/main.yaml',Path(cfg['stocks']),Path(cfg['source_note']),
                 Path(cfg['benchmark']), bundle/'configs/strategy.json',bundle/'treasury_levels.csv',source_summary]
        files += [frozen/name for name in ('hmm_conditional_cvar_daily.csv','full_q5_daily.csv','risk_weekly.csv')]
        before = {str(path):digest(path) for path in files}
        source_code = [Path(__file__),ROOT/'src/q5_execution/acceptance.py',ROOT/'src/q5_execution/admission.py',
                       ROOT/'src/q5_execution/source_history.py',ROOT/'scripts/audit_q5_data_admission.py',ROOT/'scripts/audit_q5_source_history.py']
        dump(out/'protocol.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            mode='read_only_real_data_admission_and_existing_proxy_ledger_acceptance',
            candidate_execution_authorized_by_gate=False,no_orders_submitted=True,
            source_hashes={str(p.relative_to(ROOT)):digest(p) for p in source_code}, protected_hashes=before,
            admission_config=cfg,repair_config=repair,starting_available_memory_gib=available,
            nonblind_interval=cfg['protected_intervals'],no_new_model_training=True,no_buffer_calibration=True))
        stock_dir = out/'stock_admission';stock_dir.mkdir()
        dump(out/'progress.json',dict(stage='readonly_stock_scan',pid=os.getpid()))
        stock,alignment = scan_stocks(Path(cfg['stocks']),stock_dir,cfg['alignment_date'])
        forward = audit_forward(cfg,bundle,stock_dir,digest(ROOT/'src/q5_execution/engine.py'))
        dump(out/'progress.json',dict(stage='treasury_history_and_existing_ledger',pid=os.getpid()))
        history = audit_treasury_history(source_dir,bundle/'treasury_levels.csv',stock_dir/'observed_calendar.csv',out/'treasury_history')
        dates = pd.read_csv(stock_dir/'observed_calendar.csv').observed_date
        dates = dates[dates.between(strategy['test']['begin'],strategy['test']['end'])].tolist()
        if len(dates) != strategy['test']['days']:
            raise ValueError('Frozen test calendar count changed')
        treasury = pd.read_csv(out/'treasury_history/treasury_aligned_stock_observed_dates.csv')
        groups = {}
        for name in ('hmm_conditional_cvar','full_q5'):
            daily = pd.read_csv(frozen/(name+'_daily.csv'))
            report,residuals = audit_daily_ledger(daily,treasury,dates,strategy['initial_cash'],
                strategy['costs_bps']['stock']/10000.,strategy['costs_bps']['treasury']/10000.)
            groups[name] = report
            residuals.to_csv(out/(name+'_ledger_residuals.csv'),index=False)
            dump(out/(name+'_ledger_acceptance.json'),report)
        risk, risk_rows = audit_risk_register(pd.read_csv(frozen/'risk_weekly.csv'),
            pd.read_csv(frozen/'hmm_conditional_cvar_daily.csv'),repair['risk_tolerance'])
        if risk['rebalances'] != strategy['test']['rebalances']:
            raise ValueError('Frozen rebalance count changed')
        dump(out/'risk_register_acceptance.json',risk)
        risk_rows.to_csv(out/'risk_register_checked.csv',index=False)
        # 官方历史与账目一致不能产生缺失的历史状态、原训练证据或逐股事件。
        checks = {name:'unverified' for name in cfg['required_checks']}
        checks['identity_structure'] = stock['identity_structure']
        checks['forward_calibration'] = 'blocked_no_admitted_development_records'
        checks['tradable_defensive_asset'] = 'blocked_index_only'
        checks['historical_security_master'] = 'unverified'
        checks['stock_event_ledger'] = 'missing_per_security_orders_fills_holdings'
        required = [*cfg['required_checks'],'historical_security_master','stock_event_ledger']
        try: require_admission(checks,required)
        except ValueError as exc: gate = str(exc)
        else: raise AssertionError('Incomplete evidence unexpectedly admitted')
        after = {str(path):digest(path) for path in files}
        if before != after: raise ValueError('Protected input changed during acceptance')
        result = dict(audit_completed=True,accepted_for_real_execution=False,candidate_execution_started=False,
            status='completed_blocked_by_missing_business_evidence',gate=gate,checks=checks,
            blocked_checks=[k for k in required if checks[k]!='passed'],stock=stock,alignment=alignment,
            treasury_history=history,existing_proxy_ledgers=groups,existing_risk_register=risk,
            admitted_forward_records=forward['eligible_records'],rejected_frozen_forward_records=forward['candidate_records'],
            source_unchanged=True,bundle_files_verified=len(bundle_manifest),frozen_result_files_verified=len(original_manifest),
            seconds=time.perf_counter()-started)
        dump(out/'summary.json',result)
        dump(out/'progress.json',dict(stage='completed',accepted_for_real_execution=False,candidate_execution_started=False))
        dump(out/'manifest.json',{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()})
        print(json.dumps(dict(output=str(out),status=result['status'],blocked_checks=result['blocked_checks'],
            ledger_numeric_pass={k:v['all_numeric_checks_passed'] for k,v in groups.items()},
            executed_exceedances=risk['executed_exceedances'],seconds=result['seconds']),ensure_ascii=False,indent=2))
        return result
    except Exception:
        dump(out/'failure.json',dict(traceback=traceback.format_exc(),candidate_execution_started=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts/q5-real-acceptance'/datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    run(parser.parse_args().out)
