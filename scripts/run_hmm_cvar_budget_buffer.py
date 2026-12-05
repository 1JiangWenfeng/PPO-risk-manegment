"""Compare one historically calibrated HMM-CVaR buffer with the frozen HMM account."""
import argparse
import csv
from datetime import datetime
import gc
import json
from pathlib import Path

import numpy as np
import psutil

from report_joint_bond_selection import audit_account, verify_files
from report_three_methods import extra_metrics
from run_treasury_reference import (
    BEGIN, CORRECTED, END, REPO, HMMJointEnvironment, JointMarket,
    _evaluate, _inputs, read, save_json, digest, status, validate_market_sources,
)
from cvar_portfolio.multiasset_ppo.joint_run import _verify_ledger


CONFIG = REPO / "configs/hmm-cvar-budget-buffer.json"
TOLERANCE = 2e-6


class BufferedHMM(HMMJointEnvironment):
    def __init__(self, *args, cvar_buffer, **kwargs):
        super().__init__(*args, **kwargs)
        self.cvar_buffer = cvar_buffer

    def _target(self, latent):
        result = super()._target(latent)
        cert = result[1]["certificate"]
        if cert["turnover_relaxed"]:
            raise ValueError(f"Calibrated buffer infeasible under original turnover limit on "
                             f"{self.market.dates[self.day]}")
        if cert["target_cvar"] > cert["optimization_budget"] + TOLERANCE:
            raise ValueError("Target CVaR exceeds buffered optimization limit")
        return result


def decisions(path):
    with (path / "decisions.jsonl").open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def execution_risks(env, folder, steps):
    """Recalculate post-trade risk from saved quantities on the signal's scenario."""
    by_date = {step["order"]["execution_date"]: step for step in steps}
    market = env.market
    results = []
    with (folder / "ledger.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            step = by_date.get(row["date"])
            if step is None:
                continue
            signal = int(np.searchsorted(market.dates, step["signal_date"]))
            weights = {c: amount * row["markets"][c] / row["nav"] for c, amount in row["units"].items()}
            post, _, _ = env._risk(signal, weights)
            cert = step["target"]["certificate"]
            assert market.dates[signal-1] == step["cutoff"] < step["signal_date"] < row["date"]
            np.testing.assert_allclose(max(0., post-cert["budget"]), step["execution_excess"],
                                       atol=1e-10, rtol=0)
            results.append(dict(signal=step["signal_date"], cutoff=step["cutoff"],
                                execution=row["date"], budget=cert["budget"],
                                target_cvar=cert["target_cvar"], execution_cvar=post,
                                deterioration=max(0., post-cert["target_cvar"])))
    assert len(results) == len(steps) == len(by_date)
    return results


def calibration(market, output, dates, quantile):
    folder = output / "calibration"
    folder.mkdir()
    env = HMMJointEnvironment(market, *dates, True, record_dir=folder)
    env.reset()
    for _ in env.signals:
        env.step(np.zeros(3))
    assert _verify_ledger(folder, env) < 1e-6
    assert all(not d["target"]["certificate"]["turnover_relaxed"] for d in env.decisions)
    gaps = execution_risks(env, folder, env.decisions)
    assert gaps[-1]["execution"] <= dates[1] < BEGIN
    buffer = float(np.quantile([row["deterioration"] for row in gaps], quantile, method="higher"))
    if not 0 < buffer < 1.:
        raise ValueError("calibrated CVaR buffer must be positive and finite")
    save_json(output/"calibration.json", dict(dates=dates, quantile=quantile, buffer=buffer,
            method="higher", signals=len(gaps), risk_deteriorations=gaps))
    return buffer


def breach_stats(excesses):
    excess = np.asarray(excesses, float)
    above = excess[excess > TOLERANCE]
    return dict(count=len(above), sum_bp=float(above.sum()*10000),
                median_bp=float(np.median(above)*10000) if len(above) else 0.,
                max_bp=float(above.max()*10000) if len(above) else 0.)


def compare(output, baseline, protocol, buffer, buffered_metrics):
    runs = {
        "original": (baseline/"hmm_cvar", read(baseline/"metrics.json")["hmm_cvar"]),
        "buffered": (output/"buffered", buffered_metrics),
    }
    accounts, keys, flat_rows = {}, {}, []
    for name, (path, metrics) in runs.items():
        result, rows, steps = audit_account(path, metrics)
        result["execution_breaches_detail"] = breach_stats([d["execution_excess"] for d in steps])
        result["daily_breaches_detail"] = breach_stats([d["excess"] for d in rows])
        result["binding_targets"] = sum(
            abs(d["target"]["certificate"]["target_cvar"]
                - d["target"]["certificate"].get("optimization_budget", d["target"]["certificate"]["budget"]))
            <= TOLERANCE for d in steps)
        result["target_optimization_breaches"] = 0
        signal_keys, budgets, proposals = [], [], []
        for step in steps:
            cert = step["target"]["certificate"]
            assert cert["controlled"] and not cert["turnover_relaxed"] and cert["turnover_cap"] == .5
            assert cert["target_turnover"] <= .5 + TOLERANCE
            limit = cert.get("optimization_budget", cert["budget"])
            assert abs(limit - cert["budget"] + (buffer if name == "buffered" else 0.)) < 1e-12
            result["target_optimization_breaches"] += int(cert["target_cvar"] > limit + TOLERANCE)
            signal_keys.append((step["cutoff"], step["signal_date"], step["order"]["execution_date"]))
            budgets.append(cert["budget"])
            proposals.append(step["proposal"])
        assert result["target_optimization_breaches"] == result["target_breaches"] == 0
        keys[name] = (signal_keys, [r["date"] for r in rows], budgets, [r["budget"] for r in rows], proposals)
        for period, summary in {"full": result["full"], **result["annual"]}.items():
            chosen = rows if period == "full" else [r for r in rows if r["date"]//10000 == int(period)]
            ex = steps if period == "full" else [r for r in steps if r["order"]["execution_date"]//10000 == int(period)]
            extra_metrics(chosen, summary)
            summary["execution_breaches"] = sum(d["execution_excess"] > TOLERANCE for d in ex)
            row = dict(account=name, period=period, **summary)
            for key in ("average_categories", "category_min", "category_max"):
                row.update({f"{key}_{asset}": value for asset, value in
                            zip(("stock", "bond", "gold", "cash"), row.pop(key))})
            flat_rows.append(row)
        accounts[name] = result
    old, new = keys.values()
    assert old[:2] == new[:2]
    for a, b in zip(old[2:], new[2:]):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    save_json(output/"comparison.json", dict(status="audited_research_unverified",
        buffer=buffer, protocol=protocol, accounts=accounts, common_calendar=True,
        common_budget=True, common_hmm_preferences=True))
    with (output/"comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)


def run(output):
    config = read(CONFIG)
    baseline = REPO / config["baseline_run"]
    baseline_config = read(baseline/"experiment.json")
    assert config["evaluation_dates"] == baseline_config["evaluation"] == [BEGIN, END]
    assert baseline_config["risk_reference"] == "treasury_q5"
    assert baseline_config["bond_selection"] == "q5" and not baseline_config["load_etf_history"]
    assert not config["allow_turnover_relaxation"]
    if psutil.disk_usage(str(REPO)).free / 2**30 < baseline_config["minimum_free_disk_gib"]:
        raise RuntimeError("RESOURCE_BLOCKED: insufficient disk space")
    status(output, "verify_common_sources")
    count = verify_files(baseline)
    code = read(baseline/"code.json")
    changes = {"allocation.py", "joint_environment.py", "policy.py", "training.py"}
    for name, value in code.items():
        if Path(name).name not in changes:
            assert digest(REPO/name) == value, name
    paths = set(code) | {CONFIG.relative_to(REPO).as_posix(), Path(__file__).relative_to(REPO).as_posix()}
    current_code = {name: digest(REPO/name) for name in sorted(paths)}
    save_json(output/"code.json", current_code)
    protocol = dict(**config, baseline_manifest_sha256=digest(baseline/"complete.json"),
                    baseline_verified_files=count, common=read(baseline/"protocol.json"))
    save_json(output/"protocol.json", protocol)
    assert validate_market_sources() == read(baseline/"market-source-check.json")
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                       REPO.parent/"数据/03_黄金资产.zip", "q5", load_etf=False)
    assert inputs == read(baseline/"inputs.json")
    assert bonds.selection_evidence == {int(k): v for k, v in read(baseline/"bond-selection.json").items()}
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True, risk_reference="treasury_q5")
    save_json(output/"inputs.json", inputs)
    status(output, "calibrate_on_pre_2024_history", through=config["calibration_dates"][1])
    buffer = calibration(market, output, config["calibration_dates"], config["calibration_quantile"])
    gc.collect()
    status(output, "evaluate_buffered", buffer_bp=buffer*10000)
    def buffered_environment(*args, **kwargs):
        return BufferedHMM(*args, cvar_buffer=buffer, **kwargs)
    metrics = _evaluate(market, output/"buffered", environment_type=buffered_environment)
    save_json(output/"metrics.json", {"buffered": metrics})
    status(output, "audit_and_compare")
    compare(output, baseline, protocol, buffer, metrics)
    for name, expected in current_code.items():
        assert digest(REPO/name) == expected, name
    status(output, "completed_research_unverified")
    save_json(output/"complete.json", dict(status="completed_research_unverified",
        files={p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.output)
    except Exception as exc:
        save_json(args.output/"failed.json", dict(status="failed", reason=repr(exc),
                  local_time=datetime.now().isoformat()))
        raise
