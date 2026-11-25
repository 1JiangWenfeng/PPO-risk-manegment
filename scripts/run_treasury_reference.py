"""Frozen experiment A: direct treasury Q5 reference, fresh annual PPO, three accounts."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cvar_portfolio.multiasset_ppo.data import REPO, digest, save_json, validate_market_sources
from cvar_portfolio.multiasset_ppo.joint_run import (
    _inputs, _evaluate, CORRECTED, YEARS, HISTORY_START, BEGIN, END,
)
from cvar_portfolio.multiasset_ppo.environment import calendar
from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.multiasset_ppo.report_baselines import FullQ5Environment, HMMJointEnvironment
from cvar_portfolio.multiasset_ppo.training import PPOConfig, load_checkpoint, train_ppo


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def status(output, stage, **values):
    item = dict(stage=stage, local_time=datetime.now().isoformat(), **values)
    save_json(output/"status.json", item)
    print(json.dumps(item), flush=True)


def run(output, *, preflight_only=False):
    config_path = REPO/"configs/report-three-methods-treasury-reference.json"
    config = read(config_path)
    resources = dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                     free_disk_gib=psutil.disk_usage(str(REPO)).free/2**30)
    save_json(output/"resources.json", resources)
    if resources["available_memory_gib"] < config["minimum_available_memory_gib"]:
        raise RuntimeError("RESOURCE_BLOCKED: available memory below 5 GiB launch line")
    if resources["free_disk_gib"] < config["minimum_free_disk_gib"]:
        raise RuntimeError("RESOURCE_BLOCKED: free disk below 3 GiB")
    common = read(REPO/config["previous_protocol"])
    common.update(id=config["id"], risk_budget=config["risk_budget"],
                  ppo_training=config["ppo_training"], load_etf_history=False)
    save_json(output/"protocol.json", common)
    save_json(output/"experiment.json", dict(**config, ppo=asdict(PPOConfig())))
    paths = list((REPO/"src/cvar_portfolio/multiasset_ppo").glob("*.py"))
    paths += [Path(__file__).resolve(), config_path,
              REPO/"scripts/report_three_methods.py", REPO/"scripts/report_joint_bond_selection.py"]
    save_json(output/"code.json", {p.relative_to(REPO).as_posix():digest(p) for p in paths})
    status(output, "verify_inputs")
    save_json(output/"market-source-check.json", validate_market_sources())
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                      REPO.parent/"数据/03_黄金资产.zip", "q5", load_etf=False)
    old = read(REPO/config["previous_ppo"]/"inputs.json")
    assert inputs == {k:v for k,v in old.items() if k != "etf"}
    assert base.etf is None and base.etf_dir is None
    save_json(output/"inputs.json", inputs)
    save_json(output/"bond-selection.json", bonds.selection_evidence)
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True,
                         risk_reference="treasury_q5")
    signals, _ = calendar(base.dates, BEGIN, END, market.ready)
    assert len(signals) == 142
    bindings = {}
    for year, expected in zip(YEARS, (152, 204, 256)):
        first = next(i for i in signals if market.dates[i+1]//10000 == year)
        through = int(market.dates[first-1])
        env = JointEnvironment(market, HISTORY_START, through, True)
        assert len(env.signals) == expected
        old_binding = read(REPO/config["previous_ppo"]/f"policy-{year}/complete.json")
        assert old_binding["last_training_date"] == through
        assert old_binding["first_signal"] == int(market.dates[first])
        bindings[year] = dict(last_training_date=through, first_signal=int(market.dates[first]),
                              training_decisions=expected)
    save_json(output/"annual-boundaries.json", bindings)
    status(output, "preflight_all_history")
    probe = JointEnvironment(market, HISTORY_START, END, True)
    checks = []
    for index, day in enumerate(probe.signals):
        probe.reset()
        probe.day = int(day)
        context = market.context(int(day))
        _, target, _, _, _, _ = probe._target(np.zeros(3))
        cert = target["certificate"]
        assert abs(cert["budget"]-context[-1]) < 1e-10
        assert cert["target_cvar"] <= context[-1]+2e-6
        assert not cert["turnover_relaxed"]
        checks.append(dict(signal=int(market.dates[day]), budget=context[-1],
                           target_cvar=cert["target_cvar"],
                           target_turnover=cert["target_turnover"]))
        if index % 40 == 0:
            status(output, "preflight_all_history", completed=index+1, total=len(probe.signals))
    save_json(output/"preflight.json", dict(status="passed", checks=checks,
        scope="all_history_independent_cash_starts_equal_preferences_not_all_possible_policy_paths"))
    if preflight_only:
        status(output, "preflight_complete")
        return
    results = {}
    for label, kind, controlled in (("full_q5", FullQ5Environment, False),
                                     ("hmm_cvar", HMMJointEnvironment, True)):
        status(output, "baseline", arm=label)
        results[label] = _evaluate(market, output/label, environment_type=kind, controlled=controlled)
        save_json(output/"metrics.json", results)
    policies = {}
    for year in YEARS:
        status(output, "train_ppo", year=year)
        env = JointEnvironment(market, HISTORY_START, bindings[year]["last_training_date"], True)
        folder = output/f"policy-{year}"
        train_ppo(env, folder, config=PPOConfig())
        checkpoint = folder/"checkpoint-20.pt"
        policy, normalizer, _, state = load_checkpoint(checkpoint, restore_rng=False)
        assert state["completed_episodes"] == 20
        binding = dict(**bindings[year], checkpoint_sha256=digest(checkpoint),
                       risk_reference="treasury_q5")
        save_json(folder/"complete.json", binding)
        policies[year] = (policy.eval(), normalizer)
    status(output, "evaluate_ppo")
    results["ppo_cvar"] = _evaluate(market, output/"ppo_cvar", policies)
    save_json(output/"metrics.json", results)
    for path, expected in read(output/"code.json").items():
        assert digest(REPO/path) == expected, path
    status(output, "completed_research_unverified")
    save_json(output/"complete.json", dict(status="completed_research_unverified",
        files={p.relative_to(output).as_posix():digest(p) for p in sorted(output.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.output, preflight_only=args.preflight_only)
    except Exception as exc:
        save_json(args.output/"failed.json", dict(status="failed", reason=repr(exc),
                                                local_time=datetime.now().isoformat()))
        raise
