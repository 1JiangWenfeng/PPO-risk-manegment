"""Run the common-calendar joint research controls and annual PPO-CVaR."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from shutil import copytree
import time

import numpy as np

from .data import CACHE, REPO, Market, digest, save_json
from .environment import calendar, metrics
from .forward import A500_COLUMNS
from .joint_environment import JointEnvironment
from .joint_market import BondHistory, JointMarket, read_gold
from .training import PPOConfig, load_checkpoint, train_ppo

BEGIN, END = 20240102, 20260930
HISTORY_START = 20210104
YEARS = (2024, 2025, 2026)
ARTIFACTS = REPO / "artifacts"
ETF = ARTIFACTS / "multiasset-ppo/inputs-2026-v1/etf"
BOND = ARTIFACTS / "treasury-top10/research-v2"
CORRECTED = (ARTIFACTS / "multiasset-ppo/without-a500-v2/forward-complete-2026-v1")
FIXED_ARMS = (("fixed_etf_etf", False, False), ("fixed_etf_au", False, True),
              ("fixed_top10_au", True, True))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(forward, treasury, gold, bond_selection="top10", *, load_etf=True):
    marker = _read(forward / "complete.json")
    evidence = marker["annual_evidence"]
    if (marker["years"] != list(range(2019, 2027))
            or any(tuple(e.get("excluded_features", ())) != A500_COLUMNS
                   or e["last_maturity"] >= e["cutoff_exclusive"] for e in evidence)):
        raise ValueError("the corrected causal stock scores have not completed")
    for name, expected in marker["files"].items():
        if digest(forward / name) != expected:
            raise ValueError(f"changed corrected forward score artifact: {name}")
    base = Market(forward, ETF if load_etf else None)
    if _read(forward / "stock_codes.json") != base.stocks:
        raise ValueError("stock identifiers differ from the annual forward panel")
    dates = np.load(forward / "dates.npy")
    rows = np.searchsorted(base.dates, dates)
    if not np.array_equal(base.dates[rows], dates) or not np.all(np.diff(rows) == 1):
        raise ValueError("stock calendar skips a joint information date")
    base.q = np.load(forward / "q.npy", mmap_mode="r")
    base.ranks = np.load(forward / "ranks.npy", mmap_mode="r")
    if base.q.shape != (len(rows), base.n) or base.ranks.shape != base.q.shape:
        raise ValueError("invalid stock signal panel shape")
    base.score_positions = {int(row): i for i, row in enumerate(rows)}
    bonds = BondHistory.read(treasury, BOND, base.dates, bond_selection)
    spot = read_gold(gold, base.dates)
    sources = dict(
        corrected_forward=digest(forward / "complete.json"),
        treasury=digest(treasury), treasury_model_manifest=digest(BOND / "complete.json"),
        gold=digest(gold), stock_market_manifest=digest(CACHE / "manifest.json"))
    if load_etf:
        sources['etf'] = {n: digest(ETF / n) for n in
                          ("manifest.json", "dates.npy", "prices.npy", "tradable.npy")}
    return base, bonds, spot, sources


def _verify_ledger(folder, env):
    prev = 1_000_000.
    cash = prev
    units = {}
    max_error = 0.
    for line in (folder / "ledger.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        for cf in d["cashflows"]:
            if abs(units[cf["code"]]-cf["units"]) > 1e-7:
                raise ArithmeticError("contract cash flow not based on old holding")
            cash += cf["credit"]
            if cf["kind"] == "principal":
                units.pop(cf["code"])
        for order in d["trades"]:
            qty = order["filled_delta"]
            code = order["code"]
            if not qty:
                continue
            units[code] = units.get(code, 0.)+qty
            cash -= qty*order["price"]+order["fee"]
        actual_nav = math.fsum([cash, *(u*d["markets"][c] for c, u in units.items() if u > 0)])
        amount_error = max(abs(units.get(c, 0.)-d["units"].get(c, 0.))
                           for c in set(units) | set(d["units"])) if units or d["units"] else 0.
        error = max(abs(actual_nav-d["nav"]), abs(cash-d["cash"]), amount_error)
        if error > 1e-6 or abs(d["return_net"]-(actual_nav/prev-1)) > 1e-11:
            raise ArithmeticError(f"persisted book does not reconcile on {d['date']}")
        max_error = max(error, max_error)
        units = {c: u for c, u in units.items() if u > 0}
        prev = actual_nav
    for step in env.decisions:
        cert = step["target"]["certificate"]
        if env.controlled and cert["target_cvar"]-cert["budget"] > 2e-6:
            raise ArithmeticError("target CVaR exceeded")
        weights = dict(zip(step["target_codes"], step["target"]["weights"]))
        basket = step.get("bond_basket", step.get("bond_top10"))
        selected_weight = cert["category_weights"][1]
        if cert.get("bond_transition") == "old_holdings_reduce_only":
            selected_weight = cert["selected_bond_weight"]
            if abs(selected_weight+cert["retained_bond_weight"]-cert["category_weights"][1]) > 2e-6:
                raise ArithmeticError("transition bond total mismatch")
            raw = np.asarray(step["target"]["weights"])
            if np.max(raw[cert["old_bond_indices"]]-cert["old_bond_previous_weights"], initial=0.) > 2e-6:
                raise ArithmeticError("old bond target increased")
        if basket and not np.allclose([weights[c] for c in basket],
                           selected_weight/len(basket),
                           atol=1e-9, rtol=0):
            raise ArithmeticError("target government-bond basket is not equal weight")
    return max_error


def _evaluate(market, folder, annual_policies=None, *, environment_type=JointEnvironment,
              controlled=True):
    folder.mkdir()
    env = environment_type(market, BEGIN, END, controlled, record_dir=folder)
    expected, _ = calendar(market.dates, BEGIN, END, lambda _: True)
    if len(expected) != 142 or not np.array_equal(env.signals, expected):
        raise ValueError("incomplete sample-out joint signal calendar")
    observation = env.reset()
    for i in env.signals:
        if annual_policies is None:
            action = np.zeros(3)
        else:
            import torch
            policy, normalizer = annual_policies[int(market.dates[i+1])//10000]
            with torch.inference_mode():
                z, _, _ = policy.act(torch.from_numpy(normalizer.transform(observation)),
                                     deterministic=True)
                action = z.detach().numpy()
        observation, _, _, _ = env.step(action)
    if len(env.daily) != 666:
        raise ValueError("joint account did not reach all 666 dates")
    full = metrics(env.daily)
    annual = {}
    for year in YEARS:
        rows = [dict(d) for d in env.daily if d["date"]//10000 == year]
        wealth = np.cumprod([1+r["return_net"] for r in rows])
        dd = 1-wealth/np.maximum.accumulate(np.r_[1., wealth])[1:]
        for r, value in zip(rows, dd):
            r["maximum_drawdown"] = float(value)
        annual[str(year)] = metrics(rows)
    report = dict(full=full, annual=annual, max_ledger_residual=_verify_ledger(folder, env),
                  execution_breaches=sum(s["execution_excess"] > 2e-6 for s in env.decisions),
                  turnover_relaxations=sum(s["target"]["certificate"]["turnover_relaxed"]
                                           for s in env.decisions),
                  average_target_proxy_cells=float(np.mean([s["scenario_proxy_cells"]
                                                            for s in env.decisions])))
    save_json(folder / "complete.json", report)
    return report


def run(forward, bond_source, gold_source, output, *, fixed_only=False, resume_from=None,
        bond_selection="top10"):
    if resume_from is not None:
        prior_protocol = resume_from / "experiment.json"
        previous_selection = _read(prior_protocol)["bond_selection"] if prior_protocol.exists() else "top10"
        if previous_selection != bond_selection:
            raise ValueError("cannot resume PPO across different bond selection rules")
    protocol = dict(bond_selection=bond_selection, ppo=asdict(PPOConfig()),
        selection_rule="ceil(candidate_count / 5)" if bond_selection == "q5" else "fixed Top 10",
        history_start=HISTORY_START, evaluation=[BEGIN, END],
        code={p.relative_to(REPO).as_posix(): digest(p)
              for p in sorted((REPO / "src/cvar_portfolio/multiasset_ppo").glob("*.py"))})
    save_json(output / "experiment.json", protocol)
    base, bonds, gold, sources = _inputs(forward, bond_source, gold_source, bond_selection)
    save_json(output / "inputs.json", sources)
    save_json(output / "bond-selection.json", bonds.selection_evidence)
    fixed_arms = FIXED_ARMS if bond_selection == "top10" else (("fixed_q5_au", True, True),)
    if resume_from is None:
        comparisons = {}
        for label, direct, spot in fixed_arms:
            print(f"START {label}", flush=True)
            comparisons[label] = _evaluate(
                JointMarket(base, bonds, gold, direct_bonds=direct, spot_gold=spot),
                output / label)
            save_json(output / "fixed-comparisons.json", comparisons)
    else:
        if not (resume_from / "failed.json").is_file() or _read(resume_from / "inputs.json") != sources:
            raise ValueError("resume input is not a stopped run with identical data hashes")
        comparisons = _read(resume_from / "fixed-comparisons.json")
        if set(comparisons) != {label for label, _, _ in fixed_arms}:
            raise ValueError("the resume run lacks the fixed arms")
        for label in comparisons:
            prior = resume_from / label
            if _read(prior / "complete.json") != comparisons[label]:
                raise ValueError(f"fixed control report changed: {label}")
            copytree(prior, output / label)
        save_json(output / "fixed-comparisons.json", comparisons)
    if fixed_only:
        return
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True)
    signals, _ = calendar(base.dates, BEGIN, END, market.ready)
    policies = {}
    resumed = dict(source=str(resume_from.resolve()), checkpoints={}) if resume_from else None
    for year in YEARS:
        first = next(i for i in signals if market.dates[i+1]//10000 == year)
        through = int(market.dates[first-1])
        env = JointEnvironment(market, HISTORY_START, through, True)
        folder = output / f"policy-{year}"
        print(f"START PPO {year}, last training {through}, {len(env.signals)} decisions", flush=True)
        checkpoint = None
        if resume_from is not None:
            previous = resume_from / f"policy-{year}"
            candidates = sorted(previous.glob("checkpoint-*.pt"))
            if candidates:
                checkpoint = candidates[-1]
                rollout = previous / checkpoint.with_suffix(".npz").name.replace("checkpoint-", "rollout-")
                resumed["checkpoints"][str(year)] = dict(file=checkpoint.name,
                    sha256=digest(checkpoint), previous_rollout_sha256=digest(rollout))
                save_json(output / "resume.json", resumed)
                print(f"RESUME PPO {year} from {checkpoint.name}", flush=True)
        train_ppo(env, folder, config=PPOConfig(), resume_checkpoint=checkpoint)
        policy, normalizer, _, _ = load_checkpoint(folder / "checkpoint-20.pt", restore_rng=False)
        save_json(folder / "complete.json", {
            "last_training_date": through, "first_signal": int(market.dates[first]),
            "checkpoint_sha256": digest(folder / "checkpoint-20.pt")})
        policies[year] = (policy.eval(), normalizer)
    label = f"ppo_cvar_{bond_selection}_au"
    comparisons[label] = _evaluate(market, output / label, policies)
    save_json(output / "metrics.json", comparisons)
    save_json(output / "complete.json", dict(
        status="completed_research_unverified",
        files={p.relative_to(output).as_posix(): digest(p)
               for p in sorted(output.rglob("*")) if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", default=CORRECTED, type=Path)
    parser.add_argument("--bonds", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--bond-selection", choices=("top10", "q5"), default="top10")
    parser.add_argument("--wait-for-forward", type=Path,
                        help="Wait for the named in-progress corrected-forward status file")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if args.wait_for_forward is not None:
            save_json(args.output / "waiting.json", dict(status="waiting_corrected_stock_scores",
                                                        dependency=str(args.wait_for_forward)))
            while not (args.forward / "complete.json").exists():
                state = _read(args.wait_for_forward)
                if state["status"] != "running":
                    raise RuntimeError(f"corrected stock scores stopped at {state.get('stage')}: "
                                       f"{state['status']}")
                time.sleep(10)
        run(args.forward, args.bonds, args.gold, args.output, fixed_only=args.fixed_only,
            resume_from=args.resume_from, bond_selection=args.bond_selection)
    except Exception as exc:
        save_json(args.output / "failed.json", dict(status="failed", reason=repr(exc)))
        raise


if __name__ == "__main__":
    main()
