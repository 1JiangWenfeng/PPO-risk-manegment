"""Independently recompute the frozen joint Top10/Q5 comparison from ledgers."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from datetime import datetime

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(folder):
    manifest = read(folder / "complete.json")
    assert manifest["status"] == "completed_research_unverified"
    for name, expected in manifest["files"].items():
        assert digest(folder / name) == expected, name
    return len(manifest["files"])


def performance(rows):
    returns = np.asarray([r["return_net"] for r in rows])
    wealth = np.cumprod(1+returns)
    losses = np.sort(-returns)[::-1]
    tail_count = .05*len(losses)
    whole = int(math.floor(tail_count))
    cvar = (math.fsum(losses[:whole]) + (tail_count-whole)*losses[whole])/tail_count
    volatility = float(np.std(returns, ddof=1)*np.sqrt(252))
    return dict(days=len(rows), start=rows[0]["date"], end=rows[-1]["date"],
        cumulative_return=float(wealth[-1]-1),
        annual_return=float(wealth[-1]**(252/len(rows))-1), volatility=volatility,
        sharpe=float(returns.mean()*252/volatility), cvar95=cvar,
        maximum_drawdown=float(np.max(1-wealth/np.maximum.accumulate(np.r_[1., wealth])[1:])),
        fees=math.fsum(r["fee"] for r in rows),
        risk_breach_days=sum(r["excess"] > 2e-6 for r in rows),
        average_categories=np.mean([r["categories"] for r in rows], axis=0).tolist(),
        annual_gross_turnover=math.fsum(r["gross_turnover"] for r in rows)*252/len(rows),
        requested_orders=sum(r["requests"] for r in rows),
        unfilled_orders=sum(r["unfilled"] for r in rows))


def audit_account(folder, expected):
    cash, nav, units = 1_000_000., 1_000_000., {}
    rows, max_residual = [], 0.
    for line in (folder / "ledger.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        for event in row["cashflows"]:
            assert abs(units[event["code"]]-event["units"]) < 1e-7
            assert abs(event["credit"]-event["units"]*event["amount"]) < 1e-7
            cash += event["credit"]
            if event["kind"] == "principal":
                del units[event["code"]]
        fee, gross = 0., 0.
        for trade in row["trades"]:
            filled = trade["filled_delta"]
            if not filled:
                assert trade["fee"] == 0.
                continue
            value = filled*trade["price"]
            cost = abs(value)*.0005
            assert abs(cost-trade["fee"]) < 1e-8
            cash -= value+cost
            units[trade["code"]] = units.get(trade["code"], 0.)+filled
            fee += cost
            gross += abs(value)
        units = {c: u for c, u in units.items() if u > 0}
        assert set(units) == set(row["units"])
        quantity_error = max((abs(u-row["units"][c]) for c, u in units.items()), default=0.)
        value = math.fsum([cash, *(u*row["markets"][c] for c, u in units.items())])
        error = max(abs(value-row["nav"]), abs(cash-row["cash"]), quantity_error)
        assert error < 1e-6, (row["date"], error)
        assert abs(fee-row["fee"]) < 1e-7
        net = value/nav-1
        assert abs(net-row["return_net"]) < 1e-11
        rows.append({**{k: row[k] for k in ("date", "fee", "categories", "excess", "budget")},
            "return_net": net, "gross_turnover": gross/nav,
            "requests": sum(abs(t["requested_delta"]) > 1e-7 for t in row["trades"]),
            "unfilled": sum(abs(t["unfilled_delta"]) > 1e-7 for t in row["trades"])})
        max_residual = max(max_residual, error)
        nav = value
    assert len(rows) == 666
    reports = {"full": performance(rows), "annual": {}}
    for year in (2024, 2025, 2026):
        reports["annual"][str(year)] = performance([r for r in rows if r["date"]//10000 == year])
    for section, original in [(reports["full"], expected["full"]),
                              *((reports["annual"][y], m) for y, m in expected["annual"].items())]:
        for key, value in original.items():
            np.testing.assert_allclose(section[key], value, rtol=1e-9, atol=1e-8, err_msg=key)
    decisions = [json.loads(line) for line in (folder / "decisions.jsonl").open(encoding="utf-8")]
    assert len(decisions) == 142
    target_breaches = 0
    for step in decisions:
        assert step["cutoff"] < step["signal_date"] < step["order"]["execution_date"]
        basket = step.get("bond_basket", step.get("bond_top10"))
        assert len(basket) == len(set(basket))
        weights = dict(zip(step["target_codes"], step["target"]["weights"]))
        cert = step["target"]["certificate"]
        selected_weight = cert["category_weights"][1]
        if cert.get("bond_transition") == "old_holdings_reduce_only":
            selected_weight = sum(weights[c] for c in basket)
            np.testing.assert_allclose(selected_weight, cert["selected_bond_weight"], atol=1e-9, rtol=0)
            old_codes = [step["target_codes"][i] for i in cert["old_bond_indices"]]
            assert not set(old_codes).intersection(basket)
            np.testing.assert_allclose(sum(weights[c] for c in old_codes), cert["retained_bond_weight"], atol=1e-9, rtol=0)
            np.testing.assert_allclose(selected_weight+cert["retained_bond_weight"], cert["category_weights"][1], atol=1e-9, rtol=0)
            for c in old_codes:
                assert step["order"]["delta"].get(c, 0.) <= 1e-6, "old bond buy order"
        if basket:
            np.testing.assert_allclose([weights[c] for c in basket], selected_weight/len(basket),
                                       atol=1e-9, rtol=0)
        target_breaches += cert["target_cvar"]-cert["budget"] > 2e-6
    counts = [len(d.get("bond_basket", d.get("bond_top10"))) for d in decisions]
    reports.update(max_ledger_residual=max_residual, decisions=len(decisions),
        target_breaches=int(target_breaches),
        execution_breaches=sum(d["execution_excess"] > 2e-6 for d in decisions),
        target_bond_counts=dict(min=min(counts), max=max(counts), mean=float(np.mean(counts))),
        average_target_turnover=float(np.mean([d["target"]["certificate"]["target_turnover"] for d in decisions])))
    return reports, rows, decisions


def build(top10, q5, output):
    assert not output.exists()
    verified = {"top10": verify_files(top10), "q5": verify_files(q5)}
    assert read(top10 / "inputs.json") == read(q5 / "inputs.json")
    protocol = read(q5 / "experiment.json")
    assert protocol["bond_selection"] == "q5"
    for year in (2024, 2025, 2026):
        a, b = top10 / f"policy-{year}", q5 / f"policy-{year}"
        assert read(a / "config.json") == read(b / "config.json")
        for key in ("last_training_date", "first_signal"):
            assert read(a / "complete.json")[key] == read(b / "complete.json")[key]
        assert read(b / "complete.json")["last_training_date"] < read(b / "complete.json")["first_signal"]
        training = [json.loads(s) for s in (b / "training.jsonl").open()]
        assert [r["episode"] for r in training] == list(range(1, 21))
    accounts, reference_rows, reference_decisions = {}, None, None
    selections = read(q5 / "bond-selection.json")
    by_signal = {r["signal_date"]: r for r in selections.values()}
    for row in selections.values():
        assert row["selected_count"] == (row["candidate_count"]+4)//5
        assert len(set(row["issues"])) == row["selected_count"]
        assert row["cutoff"] < row["signal_date"] and row["model_cutoff"] <= row["signal_date"]
    for root, label in ((top10, "fixed_top10_au"), (top10, "ppo_cvar_top10_au"),
                        (q5, "fixed_q5_au"), (q5, "ppo_cvar_q5_au")):
        account, rows, decisions = audit_account(root / label, read(root / "metrics.json")[label])
        if reference_rows is None:
            reference_rows, reference_decisions = rows, decisions
        assert [r["date"] for r in rows] == [r["date"] for r in reference_rows]
        np.testing.assert_allclose([r["budget"] for r in rows], [r["budget"] for r in reference_rows], atol=1e-12, rtol=0)
        assert [(d["signal_date"], d["cutoff"]) for d in decisions] == [
            (d["signal_date"], d["cutoff"]) for d in reference_decisions]
        np.testing.assert_allclose([d["target"]["certificate"]["budget"] for d in decisions],
            [d["target"]["certificate"]["budget"] for d in reference_decisions], atol=1e-12, rtol=0)
        if root == q5:
            for d in decisions:
                assert len(d["bond_basket"]) == by_signal[d["signal_date"]]["selected_count"]
                assert d["bond_selection"] == "q5"
        accounts[label] = account
    delta_keys = ("cumulative_return", "annual_return", "volatility", "sharpe", "cvar95", "maximum_drawdown", "fees")
    deltas = {mode: {k: accounts[f"{mode}_q5_au"]["full"][k]-accounts[f"{mode}_top10_au"]["full"][k]
                     for k in delta_keys} for mode in ("fixed", "ppo_cvar")}
    result = dict(status="audited_research_unverified", source_manifest_sha256={
        "top10": digest(top10 / "complete.json"), "q5": digest(q5 / "complete.json")},
        verified_files=verified, identical_inputs=True, identical_budgets=True,
        identical_training_configuration=True, accounts=accounts, q5_minus_top10=deltas)
    output.mkdir(parents=True)
    (output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = []
    for label, report in accounts.items():
        for period, row in [("full", report["full"]), *report["annual"].items()]:
            item = {"account": label, "period": period, **row}
            categories = item.pop("average_categories")
            item.update(dict(zip(("stock", "bond", "gold", "cash"), categories)))
            flat.append(item)
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    text = ["# 国债 Q5 与 Top 10 联合配置对照", "", "已逐文件核验来源，并从逐日数量、现金与净值重算全期及分年指标。", "",
        "| 账户 | 累计收益 | 年化收益 | 波动 | 夏普 | 日 CVaR95 | 最大回撤 | 费用 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, report in accounts.items():
        r = report["full"]
        text.append(f"| {label} | {r['cumulative_return']:.2%} | {r['annual_return']:.2%} | {r['volatility']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {-r['maximum_drawdown']:.2%} | {r['fees']:,.2f} |")
    text.extend(["", "| PPO 分年 | 年份 | 分段净收益 | 年化收益 | 夏普 | 日 CVaR95 | 最大回撤 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for label in ("ppo_cvar_top10_au", "ppo_cvar_q5_au"):
        for year, r in accounts[label]["annual"].items():
            text.append(f"| {label} | {year} | {r['cumulative_return']:.2%} | {r['annual_return']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {-r['maximum_drawdown']:.2%} |")
    text.extend(["", "2026 年仅至 9 月。费用为元。日 CVaR 为扣费后日收益损失的 95% 尾部均值，越小越好。最大回撤在各分段重新建立峰值。",
        "", "历史样本外已查看，单种子，国债合同现金流实付未认证。PPO 在新的债券篮子环境重新训练，差异同时包含篮子及策略适应；固定建议对照用于辅助识别。无正式模型晋升。", ""])
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")
    (output / "complete.json").write_text(json.dumps(dict(status="audited_research_unverified",
        completed_local=datetime.now().isoformat(), files={p.name: digest(p) for p in output.iterdir() if p.is_file()}),
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "deltas": deltas, "verified_files": verified}, ensure_ascii=False))
    return result


def update_documents(result, output):
    repo = Path(__file__).resolve().parents[1]
    r = result["accounts"]["ppo_cvar_q5_au"]["full"]
    d = result["q5_minus_top10"]["ppo_cvar"]
    relative = output.resolve().relative_to(repo).as_posix()
    description = (f"2026-11-25 国债 Q5 联合 PPO 已完成三个年度各 20 轮及 666 日/142 次样本外调仓。"
        f"年化 {r['annual_return']:.6%}、夏普 {r['sharpe']:.6f}、实现日 CVaR95 {r['cvar95']:.6%}、"
        f"最大回撤幅度 {r['maximum_drawdown']:.6%}。相对 Top 10，夏普变化 {d['sharpe']:+.6f}、"
        f"日 CVaR 变化 {d['cvar95']*10000:+.4f}bp。两组监督评分与输入哈希、风险预算、年度训练配置一致，"
        "分别训练 PPO。四账户的全期/分年指标从落盘数量现金账本独立复算，来源哈希核验通过。"
        f"证据 {relative}/comparison.json。历史非盲、单种子、合同现金流实付未认证，不晋升。")
    for name in ("AGENTS.md", "docs/项目说明.md", "docs/版本迭代记录.md"):
        with (repo / name).open("a", encoding="utf-8") as stream:
            stream.write("\n\n## 2026-11-25：国债 Q5 联合 PPO 回测完成\n\n"+description+"\n")
    report = repo / "docs/国债Q5联合PPO-CVaR回测对照.md"
    with report.open("a", encoding="utf-8") as stream:
        stream.write("\n## 最终结果与核验\n\n"+description+"\n\n")
        stream.write((output / "report.md").read_text(encoding="utf-8").replace(
            "# 国债 Q5 与 Top 10 联合配置对照", "### 完整对比表", 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top10", type=Path, required=True)
    parser.add_argument("--q5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-completion", action="store_true",
                        help="Finish this one finite experiment after its training completion marker")
    parser.add_argument("--update-project-docs", action="store_true")
    args = parser.parse_args()
    try:
        if args.wait_for_completion:
            deadline = time.monotonic()+6*3600
            while not (args.q5 / "complete.json").exists():
                if (args.q5 / "failed.json").exists():
                    raise RuntimeError(f"training failed: {read(args.q5 / 'failed.json')}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("finite six-hour training completion wait expired")
                time.sleep(15)
        result = build(args.top10, args.q5, args.output)
        if args.update_project_docs:
            update_documents(result, args.output)
    except Exception as exc:
        failure = args.output.with_name(args.output.name+".failed.json")
        failure.write_text(json.dumps(dict(status="failed", reason=repr(exc), time=datetime.now().isoformat()),
                                      ensure_ascii=False, indent=2), encoding="utf-8")
        raise
