"""Independent finite trend accounts, with durable partial-failure evidence."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import traceback
import numpy as np
import polars as pl
from ..etf.artifacts import atomic_json
from .account import simulate_rotation
from .audit import audit_run
from .evaluation import evaluate_account
from .local_research import _typed
from .risk_run import verify_states, audit_risk
from .trend_targets import make_t1_targets


def decode_frozen(frozen: dict) -> dict:
    """Decode fresh account inputs without mutating the frozen source."""
    return dict(days=[date.fromisoformat(d) for d in frozen['days']],
        schedule=pl.DataFrame([{k: date.fromisoformat(v) for k, v in r.items()}
                               for r in frozen['schedule']]),
        market={date.fromisoformat(r['date']): {c: dict(q, price=Decimal(q['price']))
                for c, q in r['quotes'].items()} for r in frozen['market']},
        next_date={date.fromisoformat(r['date']): date.fromisoformat(r['next_date'])
                   for r in frozen['next_date']}, initial=Decimal(frozen['initial_cash']),
        cost=Decimal(frozen['cost']), step=Decimal(frozen['unit_step']))


def _save_policy(dest, policy):
    """Save partial decisions even when the simulator raises before returning."""
    atomic_json(dest/'targets.json', [dict(signal_date=d, weights=w) for d, w in sorted(policy.items())])
    atomic_json(dest/'decisions.json', getattr(policy, 'decisions', []))
    atomic_json(dest/'states.json', [dict(signal_date=d, **s) for d, s in getattr(policy, 'states', {}).items()])
    contracts = []
    for day, risk in getattr(policy, 'risks', {}).items():
        contracts.append(dict(signal_date=day, **{k: risk[k] for k in
            ['codes', 'equity_mask', 'equity_cap', 'groups', 'budget']}))
        # Keep executed weights written by audit_risk on a successful run.
        if not (dest/f'risk-{day}.npz').exists():
            np.savez_compressed(dest/f'risk-{day}.npz', **{k: np.asarray(risk[k]) for k in
                ['returns', 'target', 'actual', 'lower', 'upper', 'codes']},
                dates=np.array([d.isoformat() for d in risk['dates']]))
    atomic_json(dest/'risk-contracts.json', contracts)


def run_accounts(out: Path, cfg: dict, base: dict, history, treasury: str,
                 budgets: dict, frozen: dict, *, progress=None) -> dict:
    """Execute only T0/T1; never overwrite an earlier attempt or mark a run complete."""
    if cfg['arms'] != ['T0', 'T1'] or cfg['costs'] != ['0.0005'] or frozen['cost'] != '0.0005':
        raise ValueError('fixed T0/T1 single-cost accounts required')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = [arm+'__cost_0.0005' for arm in cfg['arms']]
    if any((out/name).exists() for name in names):
        raise ValueError('account output already exists; preserve prior attempt')
    summary = dict(accounts={}, completed_accounts=0, completed_fits=0)
    for arm, name in zip(cfg['arms'], names):
        dest = out/name
        dest.mkdir()
        state = dict(status='running', account_id=name, arm=arm,
                     mode='local_research_unverified', data_certified=False,
                     promotion_allowed=False, completed_fits=0)
        if arm == 'T1':
            state['risk_engine'] = 'radial_cvar.B6'
        atomic_json(dest/'status.json', state)
        if progress: progress('accounts', arm, summary['completed_accounts'])
        atomic_json(dest/'audit-inputs.json', frozen)
        policy = {}
        try:
            p = decode_frozen(frozen)
            policy = ({d: dict(w) for d, w in base.items()} if arm == 'T0' else
                make_t1_targets(base, cfg, history, treasury, budgets, p['days'],
                    p['schedule'], p['market'], p['initial'], p['cost'], p['step'], p['next_date'], name))
            result = simulate_rotation(p['days'], p['schedule'], p['market'], policy,
                p['initial'], p['cost'], p['step'], p['next_date'], account_id=name)
            atomic_json(dest/'account.json', result)
            if result['failure']:
                raise ValueError('account_failed:'+str(result['failure']))
            states = verify_states(result, policy) if arm == 'T1' else 0
            if arm == 'T1':
                audit_risk(result, policy, dest, cfg)
            measured = evaluate_account(_typed(result['ledger']), float(p['initial']),
                fills=_typed(result['fills']), positions=_typed(result['positions']),
                diagnostics=_typed(result['diagnostics']))
            measured.write_parquet(dest/'metrics.parquet')
            audit = audit_run(dest)
            if audit.get('metrics_audit') != 'passed':
                raise ValueError('persisted_audit_failed')
            audit['prefix_states_verified'] = states
            atomic_json(dest/'audit.json', audit)
            # Completion is granted only after final policy evidence is durable.
            _save_policy(dest, policy)
            state['status'] = 'completed'
            summary['completed_accounts'] += 1
        except Exception as exc:
            state.update(status='failed', error=str(exc), error_type=type(exc).__name__,
                         traceback=traceback.format_exc())
            raise
        finally:
            decisions = getattr(policy, 'decisions', [])
            state['last_decision'] = decisions[-1] if decisions else None
            try:
                if state['status'] != 'completed':
                    _save_policy(dest, policy)
            except Exception as exc:
                state.update(status='failed', error=str(exc), error_type=type(exc).__name__,
                             traceback=traceback.format_exc())
                raise
            finally:
                atomic_json(dest/'status.json', state)
                if progress: progress('accounts', arm, summary['completed_accounts'])
            summary['accounts'][name] = state
    return summary
