"""冻结Q5执行风险归因：单次诊断回放、固定状态的16组单步反事实与Shapley分解。"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

MECHANISMS = ("price_change", "trade_restrictions", "turnover_cap", "fees")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shapley(values):
    """四开关全部16组，边际贡献平均；不同机制的交互按Shapley分摊。"""
    out = np.zeros(4)
    for j in range(4):
        for mask in range(16):
            if mask & (1 << j):
                continue
            k = mask.bit_count()
            weight = math.factorial(k) * math.factorial(3-k) / math.factorial(4)
            out[j] += weight * (values[mask | (1 << j)] - values[mask])
    np.testing.assert_allclose(out.sum(), values[15]-values[0], rtol=1e-10, atol=1e-12)
    return out


def one_step(s, mask):
    """按冻结执行代码重算单个调仓；所有反事实沿用原实际期初状态和目标。"""
    price_on, restriction_on, cap_on, fee_on = [bool(mask & (1 << j)) for j in range(4)]
    mark, units, bond_mark = s["mark"], s["units"], s["bond_mark"]
    marks = s["marks"] if price_on else mark
    bond_close = s["bond_close"] if price_on else bond_mark
    stock_cost, bond_cost = (s["stock_cost"], s["bond_cost"]) if fee_on else (0., 0.)
    valid = s["valid"] if restriction_on else mark > 0
    up = s["up"] if restriction_on else np.zeros_like(valid)
    down = s["down"] if restriction_on else np.zeros_like(valid)
    can_bond = s["bond_can_trade"] if restriction_on else bond_mark > 0
    price = np.where(valid, marks, 0.)
    requested = np.divide(s["target_stock"]*s["prev_nav"], mark, out=units.copy(), where=mark>0)-units
    buy_order, sell_order = np.maximum(requested, 0.), np.maximum(-requested, 0.)
    bond_target = s["target_bond"]*s["prev_nav"]/bond_mark if bond_mark>0 else s["bond_units"]
    bond_order = bond_target-s["bond_units"]
    bond_sold = max(-bond_order, 0.) if can_bond else 0.
    bond_sell = bond_sold*bond_close
    sold = np.where(valid & ~down, sell_order, 0.)
    stock_sell = float(sold @ price)
    limit = math.inf
    cap_scale = 1.
    if cap_on and s["p"] != 0:
        limit = s["turnover_cap"]*(s["cash"]+s["receivable"]+float(units @ marks)+s["bond_units"]*bond_close)
        if stock_sell+bond_sell>limit:
            cap_scale = limit/(stock_sell+bond_sell)
            sold *= cap_scale
            stock_sell = float(sold @ price)
            bond_sold *= cap_scale
            bond_sell = bond_sold*bond_close
    available = s["cash"]+stock_sell*(1.-stock_cost)+bond_sell*(1.-bond_cost)
    bought = np.where(valid & ~up, buy_order, 0.)
    wanted = float(bought @ price)*(1.+stock_cost)
    buy_scale = min(1., available/wanted, limit*(1.+stock_cost)/wanted) if wanted>0 else 1.
    bought *= buy_scale
    stock_buy = float(bought @ price)
    available -= stock_buy*(1.+stock_cost)
    unfilled = float((buy_order-bought) @ mark)
    reserved = min(max(available, 0.), unfilled)
    bond_bought = 0.
    if can_bond and bond_order>0:
        bond_bought = min(bond_order, bond_order*bond_mark/bond_close,
                         max(available-reserved, 0.)/(bond_close*(1.+bond_cost)),
                         max(limit-stock_buy, 0.)/bond_close)
    bond_buy = bond_bought*bond_close
    cash = max(available-bond_buy*(1.+bond_cost), 0.)
    end_units = units+bought-sold
    end_bonds = s["bond_units"]+bond_bought-bond_sold
    stock_value = end_units*marks
    bond_value = end_bonds*bond_close
    nav = cash+stock_value.sum()+bond_value+s["receivable"]
    fee = (stock_buy+stock_sell)*stock_cost+(bond_buy+bond_sell)*bond_cost
    return dict(weights=np.r_[stock_value/nav, bond_value/nav], nav=nav, cash=cash, fee=fee,
                stock_units=end_units, bond_units=end_bonds, cap_scale=cap_scale, buy_scale=buy_scale,
                blocked_buy_value=float(np.where(~valid | up, buy_order, 0.) @ mark),
                blocked_sell_value=float(np.where(~valid | down, sell_order, 0.) @ mark),
                blocked_buy_count=int(((buy_order>1e-12)&(~valid | up)).sum()),
                blocked_sell_count=int(((sell_order>1e-12)&(~valid | down)).sum()))


def smoke_test():
    values = {mask: 3.+sum((j+1) for j in range(4) if mask & 1<<j)+
              (8. if mask & 3 == 3 else 0.) for mask in range(16)}
    np.testing.assert_allclose(shapley(values), [5., 6., 3., 4.])
    s = dict(mark=np.array([10.]), units=np.array([0.]), bond_mark=100., marks=np.array([10.]),
             bond_close=100., stock_cost=.001, bond_cost=.0005, valid=np.array([True]),
             up=np.array([False]), down=np.array([False]), bond_can_trade=True,
             target_stock=np.array([.75]), target_bond=.25, prev_nav=1000., bond_units=0.,
             p=0, turnover_cap=.5, cash=1000., receivable=0.)
    base, fee = one_step(s, 0), one_step(s, 8)
    np.testing.assert_allclose(base["weights"], [.75, .25])
    assert fee["weights"][0]>.75 and fee["nav"]<1000
    np.testing.assert_allclose(fee["nav"]+fee["fee"], 1000.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--stocks", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    try:
        import psutil
        smoke_test()
        memory = psutil.virtual_memory().available/2**30
        if memory<4:
            raise RuntimeError(f"可用内存不足4GiB: {memory:.3f}")
        for proc in psutil.process_iter(["pid", "cmdline"]):
            cmd = proc.info["cmdline"] or []
            if proc.pid not in {os.getpid(), os.getppid()} and any(
                Path(x).name in {"attribute_q5_execution_risk.py", "replay_portable_q5_parquet.py"} for x in cmd):
                raise RuntimeError(f"已有复现/归因进程: {proc.pid}")
        sys.path.insert(0, str(args.bundle.resolve()))
        from q5risk import __main__ as upstream
        from q5risk.allocator import cvar
        from replay_portable_q5_parquet import execution_quotes_from_parquet
        cfg = upstream.read_json("configs/strategy.json")
        upstream.verify()
        source_paths = {"stocks": args.stocks, "benchmark": args.benchmark,
                        "treasury": args.bundle/"treasury_levels.csv"}
        hashes = {k:fingerprint(v) for k,v in source_paths.items()}
        for key, label in (("stocks", "stocks_parquet"),("benchmark", "benchmark_xlsx"),("treasury", "treasury_csv")):
            assert hashes[key] == cfg["inputs"][label]
        reference_risk = pd.read_csv(args.reference/"results/risk_weekly.csv")
        records, counterfactuals, details, vectors = [], [], [], {}
        original_replay = upstream.replay_treasury
        dump(args.output/"protocol.json", dict(
            method="fixed_actual_start_and_frozen_target_exact_4_factor_shapley_16_local_counterfactuals",
            mechanisms=MECHANISMS, reference=str(args.reference), bundle=str(args.bundle),
            inputs=hashes, script_sha256=fingerprint(Path(__file__)), memory_gib=memory,
            nonblind=True, no_parameter_selection=True, scope="single_step_risk_not_counterfactual_return_backtest",
            note="价格变化含按旧价数量在新价成交及资金约束交互；四因素Shapley归因于CVaR水平，超限计数不作可加分摊。"))
        dump(args.output/"progress.json", dict(status="running", pid=os.getpid(), started=started))

        def instrumented(*a, **kw):
            if kw.get("target_policy") is None:
                return original_replay(*a, **kw)
            original_target, original_after = kw["target_policy"], kw["after_execution"]
            saved = {}

            def target(p, stocks, bonds):
                # 仅读取原始执行栈：不改变原函数、输入数组或输出权重。
                local = sys._getframe(1).f_locals
                for name in ("units", "mark", "marks"):
                    saved[name] = local[name].copy()
                for name in ("cash", "prev_nav", "bond_units", "bond_mark", "bond_close", "receivable"):
                    saved[name] = float(local[name])
                t = local["t"]
                direction = np.where(np.isfinite(local["pct_change"][t]), local["pct_change"][t],
                                     local["stock_close"][t]-local["mark"])
                saved.update(p=p, valid=local["stock_valid"][t].copy(),
                             up=local["one_price"][t]&((direction>0)|~np.isfinite(direction)),
                             down=local["one_price"][t]&((direction<0)|~np.isfinite(direction)),
                             bond_can_trade=bool(local["bond"].tradable[t] and local["bond"].close[t+1]>0),
                             stock_cost=local["stock_cost"], bond_cost=local["bond_cost"],
                             turnover_cap=local["turnover_cap"])
                assert local["bond"].continuous and local["bond"].lot == 1 and not local["bond"].distributions
                assert saved["receivable"] == 0
                result = original_target(p, stocks, bonds)
                saved["target_stock"], saved["target_bond"] = result[0].copy(), float(result[1])
                return result

            def after(p, stocks, bonds, turnover):
                original_after(p, stocks, bonds, turnover)
                local = sys._getframe(1).f_locals
                closure = inspect.getclosurevars(original_after).nonlocals
                ids, scenarios, probabilities = closure["scenario"]
                audit = closure["audit"][p]
                budget = float(audit["budget"])
                expected = reference_risk.iloc[p]
                for field in ("budget", "executed_cvar", "executed_stock", "executed_bond"):
                    np.testing.assert_allclose(audit[field], expected[field], rtol=1e-7, atol=1e-10)
                target_w = np.r_[saved["target_stock"], saved["target_bond"]]
                target_risk = cvar(scenarios @ target_w[np.r_[ids,len(stocks)]], .95, probabilities)
                values = {}
                states = {}
                for mask in range(16):
                    state = one_step(saved, mask)
                    risk = cvar(scenarios @ state["weights"][np.r_[ids,len(stocks)]], .95, probabilities)
                    values[mask], states[mask] = risk, state
                    counterfactuals.append(dict(execution_date=audit["execution_date"], mask=mask,
                        **{name: bool(mask & 1<<j) for j,name in enumerate(MECHANISMS)}, cvar=risk,
                        signed_excess=risk-budget, breach=risk>budget+2e-6,
                        stock_weight=float(state["weights"][:-1].sum()), bond_weight=float(state["weights"][-1])))
                actual = states[15]
                np.testing.assert_allclose(actual["weights"], np.r_[stocks,bonds], rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(actual["nav"], local["nav"], rtol=1e-12, atol=1e-8)
                np.testing.assert_allclose(actual["cash"], local["cash"], rtol=1e-10, atol=1e-7)
                np.testing.assert_allclose(actual["stock_units"], local["units"], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(values[15], audit["executed_cvar"], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(values[0], target_risk, rtol=1e-10, atol=1e-12)
                contrib = shapley(values)
                record = dict(signal_date=audit["signal_date"], execution_date=audit["execution_date"],
                    budget=budget, target_cvar=target_risk, actual_cvar=values[15],
                    target_slack=budget-target_risk, signed_excess=values[15]-budget,
                    excess=max(0.,values[15]-budget), breached=bool(values[15]>budget+2e-6),
                    **{name+"_contribution":float(contrib[j]) for j,name in enumerate(MECHANISMS)},
                    target_stock=float(target_w[:-1].sum()), actual_stock=float(stocks.sum()),
                    fee_fraction=float(actual["fee"]/actual["nav"]),
                    price_only_cvar=values[1], no_price_cvar=values[14], no_fee_cvar=values[7],
                    no_restrictions_cvar=values[13], no_cap_cvar=values[11],
                    blocked_buy_value=actual["blocked_buy_value"], blocked_sell_value=actual["blocked_sell_value"],
                    blocked_buy_count=actual["blocked_buy_count"], blocked_sell_count=actual["blocked_sell_count"],
                    sell_cap_scale=actual["cap_scale"], stock_buy_scale=actual["buy_scale"],
                    additive_error=float(values[15]-budget-(-record_slack(target_risk,budget)+contrib.sum())),
                    weight_identity_max_error=float(np.max(np.abs(actual["weights"]-np.r_[stocks,bonds]))))
                records.append(record)
                vectors[str(audit["execution_date"])] = np.vstack((target_w, actual["weights"], states[1]["weights"], states[7]["weights"]))
                details.append(dict(execution_date=audit["execution_date"],
                    previous_nav=saved["prev_nav"], actual_nav=actual["nav"], fee=actual["fee"],
                    previous_cash=saved["cash"], final_cash=actual["cash"],
                    scenario_sha256=hashlib.sha256(np.ascontiguousarray(scenarios).tobytes()).hexdigest(),
                    probabilities_sha256=hashlib.sha256(np.ascontiguousarray(probabilities).tobytes()).hexdigest()))
                if p%20==0 or p==141:
                    print(f"归因调仓 {p+1}/142", flush=True)

            kw["target_policy"], kw["after_execution"] = target, after
            return original_replay(*a, **kw)

        upstream.execution_quotes = execution_quotes_from_parquet
        upstream.replay_treasury = instrumented
        runargs = argparse.Namespace(stocks=args.stocks, quotes=args.stocks, benchmark=args.benchmark,
            treasury=source_paths["treasury"], output=args.output/"replay", model="ensemble", strict=False)
        result = upstream.run(runargs)
        assert len(records)==142
        for name in ("hmm_conditional_cvar_daily.csv", "full_q5_daily.csv", "risk_weekly.csv"):
            original = pd.read_csv(args.reference/"results"/name)
            observed = pd.read_csv(args.output/"replay"/name)
            pd.testing.assert_frame_equal(original, observed, check_exact=False, rtol=1e-7, atol=1e-9)
        frame, counter = pd.DataFrame(records), pd.DataFrame(counterfactuals)
        frame.to_csv(args.output/"attribution.csv",index=False,encoding="utf-8-sig")
        counter.to_csv(args.output/"counterfactuals.csv",index=False,encoding="utf-8-sig")
        np.savez_compressed(args.output/"weights.npz",**vectors)
        dump(args.output/"step_details.json",details)
        def subset_summary(f):
            return dict(count=len(f), signed_excess_sum_bp=float(f.signed_excess.sum()*10000),
                positive_excess_sum_bp=float(f.excess.sum()*10000),
                target_residual_sum_bp=float(-f.target_slack.sum()*10000),
                contributions_sum_bp={name:float(f[name+"_contribution"].sum()*10000) for name in MECHANISMS},
                contributions_mean_bp={name:float(f[name+"_contribution"].mean()*10000) for name in MECHANISMS})
        no_switch_counts = {name:int((frame[column]>frame.budget+2e-6).sum()) for name,column in
                            [("no_price","no_price_cvar"),("no_fee","no_fee_cvar"),
                             ("no_restrictions","no_restrictions_cvar"),("no_cap","no_cap_cvar") ]}
        after_hashes = {k:fingerprint(v) for k,v in source_paths.items()}
        assert hashes==after_hashes
        summary = dict(completed=True, original_breaches=int(frame.breached.sum()),
            all_rebalances=subset_summary(frame), breached_rebalances=subset_summary(frame[frame.breached]),
            remaining_breaches_by_local_switch=no_switch_counts,
            largest_excess=frame.nlargest(10,"excess").to_dict("records"),
            target_slack_within_002bp=int((frame.target_slack.abs()<=2e-6).sum()),
            blocked_buy_dates=int((frame.blocked_buy_count>0).sum()),
            blocked_sell_dates=int((frame.blocked_sell_count>0).sum()),
            breached_dates_with_blocks=int((frame.breached&((frame.blocked_buy_count+frame.blocked_sell_count)>0)).sum()),
            cap_has_any_effect=bool(np.max(np.abs(frame.actual_cvar-frame.no_cap_cvar))>1e-12),
            max_additive_error=float(frame.additive_error.abs().max()),
            max_weight_identity_error=float(frame.weight_identity_max_error.max()),
            reference_replay_agrees=True, original_sources_unchanged=True,
            runtime_seconds=time.time()-started, peak_working_set_gib=psutil.Process().memory_info().peak_wset/2**30,
            scope="固定原实际期初与目标的单步反事实；不是多期新策略回测或因果效果估计")
        dump(args.output/"summary.json",summary)
        dump(args.output/"progress.json",dict(status="completed",pid=os.getpid(),elapsed=time.time()-started))
        dump(args.output/"manifest.json",{str(p.relative_to(args.output)):fingerprint(p)
             for p in args.output.rglob("*") if p.is_file()})
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    except BaseException:
        (args.output/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        dump(args.output/"progress.json",dict(status="failed",pid=os.getpid(),elapsed=time.time()-started))
        raise


def record_slack(target, budget):
    return budget-target


if __name__ == "__main__":
    main()
