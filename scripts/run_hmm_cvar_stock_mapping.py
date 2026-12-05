"""One predeclared stock-preference mapping versus the frozen HMM-CVaR account."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from run_hmm_cvar_budget_buffer import (
    BEGIN, END, CORRECTED, REPO, JointMarket, _evaluate, _inputs,
    read, save_json, digest, status, validate_market_sources,
    verify_files, decisions, audit_account, extra_metrics, breach_stats,
)
from cvar_portfolio.multiasset_ppo.hmm_mapping import MappedHMM, stock_preference
from cvar_portfolio.multiasset_ppo.report_baselines import hmm_preference

CONFIG = REPO / "configs/hmm-cvar-stock-mapping.json"


def mapping_evidence(market, baseline, config):
    evidence = []
    for step in decisions(baseline/"hmm_cvar"):
        day = int(np.searchsorted(market.dates, step["signal_date"]))
        state = market.base.states.iloc[day-1]
        p = market.base.probs[day-1]
        assert state.fit_cutoff < market.dates[day-1] == step["cutoff"] < step["signal_date"]
        old = stock_preference(p, config["original_anchors"], state.alert == "red",
                               config["red_alert_stock_cap"])
        new = stock_preference(p, config["candidate_anchors"], state.alert == "red",
                               config["red_alert_stock_cap"])
        context = market.context(day)
        np.testing.assert_allclose(old, state.hybrid_stock, atol=1e-12, rtol=0)
        np.testing.assert_allclose(hmm_preference(old, context[0]), step["proposal"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(context[-1], step["target"]["certificate"]["budget"], atol=1e-12, rtol=0)
        assert new <= old+1e-12
        evidence.append(dict(signal=step["signal_date"], cutoff=step["cutoff"],
            fit_cutoff=int(state.fit_cutoff), probabilities=p.tolist(), alert=str(state.alert),
            original=old, mapped=new, budget=context[-1]))
    return evidence


def compare(output, baseline, metrics, evidence):
    accounts, saved_rows, saved_steps, csv_rows = {}, {}, {}, []
    for name, path, expected in (("original", baseline/"hmm_cvar", read(baseline/"metrics.json")["hmm_cvar"]),
                                  ("mapped", output/"mapped", metrics)):
        result, rows, steps = audit_account(path, expected)
        for d in steps:
            cert = d["target"]["certificate"]
            assert cert["controlled"] and not cert["turnover_relaxed"]
            assert cert["turnover_cap"] == .5 and cert["target_turnover"] <= .5+2e-6
            assert abs(cert.get("optimization_budget", cert["budget"])-cert["budget"]) < 1e-12
        assert result["target_breaches"] == 0
        result["mean_preference"] = np.mean([d["proposal"] for d in steps], axis=0).tolist()
        result["execution_breaches_detail"] = breach_stats([d["execution_excess"] for d in steps])
        result["daily_breaches_detail"] = breach_stats([r["excess"] for r in rows])
        for period, summary in {"full": result["full"], **result["annual"]}.items():
            subset = rows if period == "full" else [r for r in rows if r["date"]//10000 == int(period)]
            executions = steps if period == "full" else [d for d in steps if d["order"]["execution_date"]//10000 == int(period)]
            extra_metrics(subset, summary)
            summary["execution_breaches"] = sum(d["execution_excess"] > 2e-6 for d in executions)
            flat = dict(account=name, period=period, **summary)
            for field in ("average_categories", "category_min", "category_max"):
                flat.update({f"{field}_{asset}": v for asset, v in
                             zip(("stock", "bond", "gold", "cash"), flat.pop(field))})
            csv_rows.append(flat)
        accounts[name], saved_rows[name], saved_steps[name] = result, rows, steps
    old, new = saved_rows.values()
    assert [r["date"] for r in old] == [r["date"] for r in new]
    np.testing.assert_allclose([r["budget"] for r in old], [r["budget"] for r in new], atol=1e-12, rtol=0)
    for a, b, e in zip(saved_steps["original"], saved_steps["mapped"], evidence, strict=True):
        assert (a["cutoff"], a["signal_date"], a["order"]["execution_date"]) == (
            b["cutoff"], b["signal_date"], b["order"]["execution_date"])
        assert a["bond_basket"] == b["bond_basket"] and b["bond_selection"] == "q5"
        np.testing.assert_allclose(a["target"]["certificate"]["budget"],
                                   b["target"]["certificate"]["budget"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(b["proposal"][0], e["mapped"], atol=1e-12, rtol=0)
        # The bond/gold split changes only through the residual defensive budget.
        ap, bp = np.asarray(a["proposal"]), np.asarray(b["proposal"])
        np.testing.assert_allclose(ap[1:3]*(1-bp[0]), bp[1:3]*(1-ap[0]), atol=1e-12, rtol=0)
        assert ap[3] == bp[3] == 0.
    save_json(output/"comparison.json", dict(status="audited_research_unverified", accounts=accounts,
        common_calendar=True, common_budget=True, common_bond_selection=True,
        change="HMM stock preference anchors only; no budget buffer"))
    with (output/"comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    return accounts


def run(output):
    config = read(CONFIG)
    baseline = REPO/config["baseline_run"]
    experiment = read(baseline/"experiment.json")
    assert config["evaluation_dates"] == experiment["evaluation"] == [BEGIN, END]
    assert experiment["risk_reference"] == "treasury_q5" and experiment["bond_selection"] == "q5"
    assert not experiment["load_etf_history"] and config["cvar_buffer"] == 0
    resources = dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                     free_disk_gib=psutil.disk_usage(str(REPO)).free/2**30)
    save_json(output/"resources.json", resources)
    if resources["free_disk_gib"] < experiment["minimum_free_disk_gib"]:
        raise RuntimeError("RESOURCE_BLOCKED: insufficient disk space")
    status(output, "verify_common_sources")
    count = verify_files(baseline)
    code = read(baseline/"code.json")
    allowed_changes = {"allocation.py", "joint_environment.py", "policy.py", "training.py"}
    for name, expected in code.items():
        if Path(name).name not in allowed_changes:
            assert digest(REPO/name) == expected, name
    # Freeze the previously tested engine too; no engine modifications in this experiment.
    previous = read(REPO/"artifacts/joint-ppo/hmm-budget-buffer-v1/code.json")
    for name in code:
        assert digest(REPO/name) == previous[name], name
    extra = [CONFIG, Path(__file__), REPO/"src/cvar_portfolio/multiasset_ppo/hmm_mapping.py",
             REPO/"scripts/run_hmm_cvar_budget_buffer.py"]
    current = {name: digest(REPO/name) for name in sorted(set(code) | {p.resolve().relative_to(REPO).as_posix() for p in extra})}
    save_json(output/"code.json", current)
    save_json(output/"protocol.json", dict(**config, baseline_verified_files=count,
        baseline_manifest_sha256=digest(baseline/"complete.json"), common=read(baseline/"protocol.json")))
    assert validate_market_sources() == read(baseline/"market-source-check.json")
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                       REPO.parent/"数据/03_黄金资产.zip", "q5", load_etf=False)
    assert inputs == read(baseline/"inputs.json")
    assert bonds.selection_evidence == {int(k): v for k, v in read(baseline/"bond-selection.json").items()}
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True, risk_reference="treasury_q5")
    save_json(output/"inputs.json", inputs)
    status(output, "verify_original_mapping_and_common_budgets")
    evidence = mapping_evidence(market, baseline, config)
    save_json(output/"mapping-evidence.json", evidence)
    status(output, "evaluate_mapped", original_anchors=config["original_anchors"], new_anchors=config["candidate_anchors"])
    def environment(*args, **kwargs):
        return MappedHMM(*args, anchors=config["candidate_anchors"],
                         red_cap=config["red_alert_stock_cap"], **kwargs)
    metrics = _evaluate(market, output/"mapped", environment_type=environment)
    save_json(output/"metrics.json", {"mapped": metrics})
    status(output, "audit_and_compare")
    compare(output, baseline, metrics, evidence)
    for name, expected in current.items():
        assert digest(REPO/name) == expected, name
    status(output, "completed_research_unverified")
    save_json(output/"complete.json", dict(status="completed_research_unverified",
        files={p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(output)
    except Exception as exc:
        save_json(output/"failed.json", dict(status="failed", reason=repr(exc), local_time=datetime.now().isoformat()))
        raise
