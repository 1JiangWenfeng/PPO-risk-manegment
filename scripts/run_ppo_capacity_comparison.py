"""Train one wider PPO architecture and compare it with the frozen treasury-Q5 PPO."""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import gc
from pathlib import Path
from shutil import copytree

import numpy as np
import psutil

from report_joint_bond_selection import audit_account, verify_files
from report_three_methods import extra_metrics
from run_treasury_reference import (
    BEGIN, CORRECTED, END, HISTORY_START, REPO, YEARS, JointEnvironment, JointMarket,
    PPOConfig, _evaluate, _inputs, calendar, digest, load_checkpoint, read, save_json,
    status, train_ppo, validate_market_sources,
)


BASELINE = REPO / "artifacts/joint-ppo/treasury-reference-v3"
CAPACITY_FILES = {
    "src/cvar_portfolio/multiasset_ppo/policy.py",
    "src/cvar_portfolio/multiasset_ppo/training.py",
}
WIDE = (128, 64)


def resource_info():
    info = psutil.Process().memory_info()
    return dict(available_memory_gib=psutil.virtual_memory().available / 2**30,
                free_disk_gib=psutil.disk_usage(str(REPO)).free / 2**30,
                process_rss_gib=info.rss / 2**30,
                peak_working_set_gib=getattr(info, "peak_wset", info.rss) / 2**30,
                peak_private_gib=getattr(info, "peak_pagefile", info.vms) / 2**30)


def compare(output, protocol):
    accounts, daily_rows, decisions, monthly = {}, {}, {}, {}
    for label, root in (("64-64", BASELINE), ("128-64", output)):
        expected = read(root / "metrics.json")["ppo_cvar"]
        result, rows, steps = audit_account(root / "ppo_cvar", expected)
        monthly[label] = extra_metrics(rows, result["full"])
        for year, metrics in result["annual"].items():
            extra_metrics([r for r in rows if r["date"] // 10000 == int(year)], metrics)
        proposals = np.asarray([step["proposal"] for step in steps])
        targets = np.asarray([step["target"]["certificate"]["category_weights"] for step in steps])
        risks = [step["target"]["certificate"] for step in steps]
        assert all(cert["controlled"] and cert["turnover_cap"] == .5 for cert in risks)
        assert all(cert["target_turnover"] <= .5 + 2e-6 for cert in risks)
        result.update(mean_proposal=proposals.mean(axis=0).tolist(),
            mean_target=targets.mean(axis=0).tolist(),
            mean_proposal_weekly_shift=float(np.abs(np.diff(proposals, axis=0)).sum(axis=1).mean()/2),
            mean_target_weekly_shift=float(np.abs(np.diff(targets, axis=0)).sum(axis=1).mean()/2),
            mean_risk_projection=float(np.abs(proposals - targets).sum(axis=1).mean()/2),
            mean_target_cvar=float(np.mean([cert["target_cvar"] for cert in risks])),
            mean_target_budget=float(np.mean([cert["budget"] for cert in risks])))
        accounts[label], daily_rows[label], decisions[label] = result, rows, steps

    a, b = daily_rows.values()
    sa, sb = decisions.values()
    assert [r["date"] for r in a] == [r["date"] for r in b]
    assert [(d["cutoff"], d["signal_date"], d["order"]["execution_date"]) for d in sa] == [
           (d["cutoff"], d["signal_date"], d["order"]["execution_date"]) for d in sb]
    np.testing.assert_allclose([r["budget"] for r in a], [r["budget"] for r in b], rtol=0, atol=1e-12)
    np.testing.assert_allclose([r["target"]["certificate"]["budget"] for r in sa],
                               [r["target"]["certificate"]["budget"] for r in sb], rtol=0, atol=1e-12)
    assert accounts["128-64"]["target_breaches"] == 0
    result = dict(status="audited_research_unverified", baseline_manifest_sha256=digest(BASELINE/"complete.json"),
                  protocol=protocol, common_dates=True, common_reference_budgets=True, accounts=accounts,
                  monthly_returns=monthly)
    save_json(output/"comparison.json", result)
    records = []
    for name, account in accounts.items():
        for period, metrics in [("full", account["full"]), *account["annual"].items()]:
            row = dict(architecture=name, period=period, **metrics)
            for key in ("average_categories", "category_min", "category_max"):
                row.update({f"{key}_{asset}": w for asset, w in
                            zip(("stock", "bond", "gold", "cash"), row.pop(key))})
            records.append(row)
    with (output/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(output, *, resume_from=None):
    baseline_config = read(BASELINE/"experiment.json")
    reference_protocol = read(BASELINE/"protocol.json")
    baseline_training = PPOConfig(**baseline_config["ppo"])
    config = replace(baseline_training, hidden_width_1=WIDE[0], hidden_width_2=WIDE[1])
    bindings = read(BASELINE/"annual-boundaries.json")
    assert baseline_training.seed == 42 and baseline_training.episodes == 20
    assert (baseline_training.hidden_width_1, baseline_training.hidden_width_2) == (64, 64)
    assert baseline_config["evaluation"] == [BEGIN, END] and baseline_config["history_start"] == HISTORY_START
    assert baseline_config["years"] == list(YEARS) and not baseline_config["load_etf_history"]
    assert baseline_config["risk_reference"] == "treasury_q5" and baseline_config["bond_selection"] == "q5"

    status(output, "verify_baseline_and_sources")
    resources = resource_info()
    save_json(output/"resources.json", {"start": resources})
    if resources["free_disk_gib"] < baseline_config["minimum_free_disk_gib"]:
        raise RuntimeError("RESOURCE_BLOCKED: free disk below 3 GiB")
    old_code = read(BASELINE/"code.json")
    for name, expected in old_code.items():
        if name not in CAPACITY_FILES:
            assert digest(REPO/name) == expected, name
    runner = Path(__file__).resolve().relative_to(REPO).as_posix()
    files_to_record = set(old_code) | {runner}
    code = {name: digest(REPO/name) for name in sorted(files_to_record)}
    save_json(output/"code.json", code)
    verified = verify_files(BASELINE)
    frozen_preflight = read(BASELINE/"preflight.json")
    assert frozen_preflight["status"] == "passed"
    protocol = dict(reference=reference_protocol, comparison_scope="one_architecture_one_seed",
        baseline=str(BASELINE.relative_to(REPO)), baseline_verified_files=verified,
        baseline_training=asdict(baseline_training), wider_training=asdict(config),
        train_windows=bindings, historical_test_is_nonblind=True,
        preflight_sha256=digest(BASELINE/"preflight.json"))
    if resume_from is not None:
        source_protocol = read(resume_from/"protocol.json")
        assert all(source_protocol[key] == value for key, value in protocol.items())
        source_code = read(resume_from/"code.json")
        assert set(source_code) == set(code)
        assert all(code[name] == expected for name, expected in source_code.items() if name != runner)
        protocol["resume_source"] = str(resume_from)
        save_json(output/"resume-inputs.json", {
            p.relative_to(resume_from).as_posix(): digest(p)
            for p in sorted(resume_from.rglob("*")) if p.is_file()
        })
    save_json(output/"protocol.json", protocol)
    save_json(output/"market-source-check.json", validate_market_sources())
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                       REPO.parent/"数据/03_黄金资产.zip", "q5", load_etf=False)
    assert inputs == read(BASELINE/"inputs.json") and base.etf is None
    assert bonds.selection_evidence == {int(k): v for k, v in read(BASELINE/"bond-selection.json").items()}
    save_json(output/"inputs.json", inputs)
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True, risk_reference="treasury_q5")
    signals, _ = calendar(base.dates, BEGIN, END, market.ready)
    assert len(signals) == 142
    policies = {}
    for year in YEARS:
        first = next(i for i in signals if market.dates[i+1] // 10000 == year)
        cutoff = int(market.dates[first-1])
        binding = bindings[str(year)]
        assert cutoff == binding["last_training_date"] and int(market.dates[first]) == binding["first_signal"]
        env = JointEnvironment(market, HISTORY_START, cutoff, True)
        assert len(env.signals) == binding["training_decisions"]
        status(output, "train_wider_ppo", year=year, episodes=config.episodes, **resource_info())
        folder = output/f"policy-{year}"
        prior = resume_from/folder.name if resume_from is not None else None
        checkpoint = folder/f"checkpoint-{config.episodes:02d}.pt"
        prior_seal = prior/"complete.json" if prior is not None else None
        if prior_seal is not None and prior_seal.is_file():
            assert read(prior_seal)["checkpoint_sha256"] == digest(prior/checkpoint.name)
            copytree(prior, folder)
            status(output, "reuse_completed_policy", year=year, episodes=config.episodes)
        else:
            candidates = sorted(prior.glob("checkpoint-*.pt")) if prior is not None else []
            resume_checkpoint = candidates[-1] if candidates else None
            if resume_checkpoint is not None:
                status(output, "resume_wider_policy", year=year, checkpoint=str(resume_checkpoint))
            train_ppo(env, folder, config=config, resume_checkpoint=resume_checkpoint)
        policy, normalizer, optimizer, payload = load_checkpoint(checkpoint, restore_rng=False)
        del optimizer
        assert PPOConfig(**payload["config"]) == config
        assert policy.observation_dim == 62 and payload["completed_episodes"] == config.episodes
        count = sum(p.numel() for p in policy.parameters())
        assert count == 32903
        save_json(folder/"complete.json", dict(**binding, checkpoint_sha256=digest(checkpoint),
            risk_reference="treasury_q5", parameters=count, hidden_widths=list(WIDE)))
        policies[year] = (policy.eval(), normalizer)
        del env, payload
        gc.collect()
    status(output, "evaluate_wider_ppo", **resource_info())
    metrics = _evaluate(market, output/"ppo_cvar", policies)
    save_json(output/"metrics.json", {"ppo_cvar": metrics})
    del market, base, bonds, gold, policies
    gc.collect()
    status(output, "audit_and_compare", **resource_info())
    compare(output, protocol)
    for name, expected in code.items():
        assert digest(REPO/name) == expected, name
    save_json(output/"resources.json", {"start": resources, "finish": resource_info()})
    status(output, "completed_research_unverified")
    save_json(output/"complete.json", dict(status="completed_research_unverified",
        files={p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if args.resume_from is not None:
        args.resume_from = args.resume_from.resolve(strict=True)
        if not args.resume_from.is_dir() or args.output.resolve().is_relative_to(args.resume_from):
            parser.error("--output must be outside the previous run directory")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.output, resume_from=args.resume_from)
    except Exception as exc:
        save_json(args.output/"failed.json", dict(status="failed", reason=repr(exc),
                                                  local_time=datetime.now().isoformat()))
        raise
