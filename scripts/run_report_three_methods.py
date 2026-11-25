"""Replay the frozen three-method report protocol on the retained joint data."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cvar_portfolio.multiasset_ppo.data import REPO, BUNDLE, digest, save_json, validate_market_sources, audit_etf_history
from cvar_portfolio.multiasset_ppo.joint_run import _inputs, _evaluate, CORRECTED, YEARS, ETF
from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.multiasset_ppo.report_baselines import FullQ5Environment, HMMJointEnvironment
from cvar_portfolio.multiasset_ppo.training import load_checkpoint


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(output):
    pointer = read(REPO / "configs/joint-ppo-retained.json")
    source = REPO / pointer["run_directory"]
    assert digest(source / "complete.json") == pointer["run_manifest_sha256"]
    for name, expected in read(source / "complete.json")["files"].items():
        assert digest(source / name) == expected, name
    available = psutil.virtual_memory().available
    if available < 5*1024**3:
        raise RuntimeError(f"available memory below the 5 GiB launch line: {available}")
    if psutil.disk_usage(str(REPO)).free < 3*1024**3:
        raise RuntimeError("less than 3 GiB free space for new finite report accounts")
    protocol = read(REPO / "configs/report-three-methods.json")
    assert protocol["first_deployment_exemption"] is False and protocol["turnover_cap"] == .5
    assert protocol["bond_selection"] == "q5" and protocol["hmm_preference"] == "stock_state_then_defensive_inverse_vol_60"
    save_json(output / "protocol.json", protocol)
    paths = list((REPO / "src/cvar_portfolio/multiasset_ppo").glob("*.py"))
    paths += [REPO / "scripts/run_report_three_methods.py", REPO / "scripts/report_joint_bond_selection.py",
              REPO / "scripts/report_three_methods.py", REPO / "configs/report-three-methods.json"]
    paths += [REPO / "src/cvar_portfolio" / name for name in (
        "q5_multiasset/execution.py", "q5_multiasset/contracts.py", "q5_multiasset/risk.py",
        "q5_four_bucket/allocation.py")]
    paths += [BUNDLE / name for name in ("q5risk/model.py", "q5risk/regime.py")]
    save_json(output / "code.json", {str(p.relative_to(REPO)):digest(p) for p in paths})
    save_json(output / "market-source-check.json", dict(stock=validate_market_sources(), etf=audit_etf_history(ETF)))
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                      REPO.parent/"数据/03_黄金资产.zip", "q5")
    assert inputs == read(source / "inputs.json")
    save_json(output / "inputs.json", inputs)
    save_json(output / "bond-selection.json", bonds.selection_evidence)
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True)
    policies, bindings = {}, {}
    for year in YEARS:
        folder = source / f"policy-{year}"
        binding = read(folder / "complete.json")
        assert digest(folder / "checkpoint-20.pt") == binding["checkpoint_sha256"]
        policy, normalizer, _, state = load_checkpoint(folder / "checkpoint-20.pt", restore_rng=False)
        assert state["completed_episodes"] == 20
        assert binding["last_training_date"] < binding["first_signal"]
        policies[year] = (policy.eval(), normalizer)
        bindings[str(year)] = binding
    save_json(output / "checkpoint-bindings.json", bindings)
    results = {}
    # Check unchanged PPO replay before producing new baseline comparisons.
    for label, env_type, controlled in (("ppo_cvar", JointEnvironment, True),
                                       ("full_q5", FullQ5Environment, False),
                                       ("hmm_cvar", HMMJointEnvironment, True)):
        save_json(output / "status.json", dict(status="running", arm=label, time=datetime.now().isoformat()))
        print(f"START {label}", flush=True)
        results[label] = _evaluate(market, output/label, policies if label == "ppo_cvar" else None,
                                  environment_type=env_type, controlled=controlled)
        if label == "ppo_cvar":
            old = read(source / "metrics.json")["ppo_cvar_q5_au"]
            for section, rows in [("full", [None]), ("annual", [str(y) for y in YEARS])]:
                for year in rows:
                    current = results[label][section] if year is None else results[label][section][year]
                    expected = old[section] if year is None else old[section][year]
                    for key in expected:
                        np.testing.assert_allclose(current[key], expected[key], atol=1e-10, rtol=1e-10)
            # The new preference extension must not change either numerical or persisted PPO path.
            for name in ("ledger.jsonl", "decisions.jsonl"):
                assert digest(output/label/name) == digest(source/"ppo_cvar_q5_au"/name), name
            save_json(output / "ppo-equivalence.json", dict(status="exact_replay", source=str(source),
                ledger_sha256=digest(output/label/"ledger.jsonl"),
                decisions_sha256=digest(output/label/"decisions.jsonl")))
        save_json(output / "metrics.json", results)
        print(json.dumps({"arm":label, **results[label]["full"]}), flush=True)
    for name, expected in read(output / "code.json").items():
        assert digest(REPO/name) == expected, name
    save_json(output / "status.json", dict(status="completed_research_unverified", time=datetime.now().isoformat()))
    save_json(output / "complete.json", dict(status="completed_research_unverified",
        files={p.relative_to(output).as_posix():digest(p) for p in sorted(output.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.output)
    except Exception as exc:
        save_json(args.output / "failed.json", dict(status="failed", reason=repr(exc), time=datetime.now().isoformat()))
        raise
