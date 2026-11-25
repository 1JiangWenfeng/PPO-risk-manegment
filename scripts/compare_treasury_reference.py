"""Compare already-audited old/new reference accounts; no model fitting or replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report_joint_bond_selection import digest, read, verify_files
from report_three_methods import LABELS


def run(new_summary, output):
    verify_files(Path(read(new_summary/"comparison.json")["source"]))
    for name, expected in read(new_summary/"complete.json")["files"].items():
        assert digest(new_summary/name) == expected, name
    repo = Path(__file__).resolve().parents[1]
    old_file = repo/"docs/experiment-results/report-three-methods-unified-v1.json"
    old, new = read(old_file), read(new_summary/"comparison.json")
    assert new["ppo_retrained"] and not new["ppo_exact_replay"]
    assert new["protocol"]["load_etf_history"] is False
    old_run, new_run = Path(old["source"]), Path(new["source"])
    old_rows = [json.loads(s) for s in (old_run/"full_q5/ledger.jsonl").open(encoding="utf-8")]
    new_rows = [json.loads(s) for s in (new_run/"full_q5/ledger.jsonl").open(encoding="utf-8")]
    assert len(old_rows) == len(new_rows) == 666
    for a, b in zip(old_rows, new_rows):
        assert a["date"] == b["date"] and set(a["units"]) == set(b["units"])
        np.testing.assert_allclose([a["nav"], a["cash"], a["fee"]],
                                   [b["nav"], b["cash"], b["fee"]], rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose([a["units"][c] for c in sorted(a["units"])],
                                   [b["units"][c] for c in sorted(b["units"])], rtol=1e-12, atol=1e-6)
    for method in LABELS:
        for line in (new_run/method/"ledger.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            assert not {"511010.SH", "518880.SH"}.intersection(row["units"])
    budgets = {}
    for name, rows in (("old", old_rows), ("new", new_rows)):
        b = np.array([r["budget"] for r in rows])
        budgets[name] = dict(min=float(b.min()), mean=float(b.mean()), max=float(b.max()))
    budgets["mean_change_bp"] = float(np.mean([b["budget"]-a["budget"] for a,b in zip(old_rows,new_rows)])*10000)
    records = []
    keys = ("cumulative_return", "annual_return", "volatility", "sharpe", "cvar95",
            "maximum_drawdown", "calmar", "monthly_win_rate", "annual_half_turnover",
            "fees", "worst_daily_return", "risk_breach_days")
    for method in LABELS:
        for period in ("full", "2024", "2025", "2026"):
            for reference, source in (("511010", old), ("treasury_q5", new)):
                account=source["accounts"][method]
                values=account["full"] if period == "full" else account["annual"][period]
                records.append(dict(method=method, period=period, reference=reference,
                    **{k:values[k] for k in keys},
                    **dict(zip(("stock_weight", "bond_weight", "gold_weight", "cash_weight"),
                               values["average_categories"]))))
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status="audited_research_unverified", sources={str(old_file):digest(old_file),
        str(new_summary/"comparison.json"):digest(new_summary/"comparison.json")},
        full_q5_financial_path_unchanged=True, no_etf_holdings=True,
        budget_statistics=budgets, records=records)
    (output/"comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    text=["# 直接国债Q5风险参照与原511010参照对比", "",
        "2026-11-25。新方案将预算参照债端替换为同信号当期国债Q5等权情景；股票与国债监督模型、HMM、信息截止、费用和账户规则保持，PPO按原配置重新年度训练。", "",
        "## 全期收益风险", "",
        "| 方法 | 预算债端 | 累计收益 | 年化收益 | 年化波动 | 夏普 | 日CVaR95 | 最大回撤 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in records:
        if r["period"] != "full": continue
        text.append(f"| {LABELS[r['method']]} | {r['reference']} | {r['cumulative_return']:.4%} | {r['annual_return']:.4%} | {r['volatility']:.4%} | {r['sharpe']:.6f} | {r['cvar95']:.6%} | {-r['maximum_drawdown']:.4%} |")
    text += ["", "## 新预算下的分年指标", "",
        "| 年份 | 方法 | 分段收益 | 年化波动 | 夏普 | 日CVaR95 | 最大回撤 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for year in ("2024", "2025", "2026"):
        for r in records:
            if r["period"] != year or r["reference"] != "treasury_q5": continue
            text.append(f"| {year} | {LABELS[r['method']]} | {r['cumulative_return']:.4%} | {r['volatility']:.4%} | {r['sharpe']:.6f} | {r['cvar95']:.6%} | {-r['maximum_drawdown']:.4%} |")
    text += ["", "## 仓位与交易", "",
        "| 方法 | 预算债端 | 平均股票 | 平均国债 | 平均黄金 | 平均现金 | 年化半双边换手 | 总费用/元 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in records:
        if r["period"] != "full": continue
        text.append(f"| {LABELS[r['method']]} | {r['reference']} | {r['stock_weight']:.2%} | {r['bond_weight']:.2%} | {r['gold_weight']:.2%} | {r['cash_weight']:.2%} | {r['annual_half_turnover']:.4f} | {r['fees']:,.2f} |")
    text += ["", "## 预算与核验", "",
        f"旧/新预算日均值为{budgets['old']['mean']:.6%}/{budgets['new']['mean']:.6%}，日均差{budgets['mean_change_bp']:.4f}bp。预算是条件情景估计，不等于事后实现日CVaR。",
        "满仓Q5的666日持仓、现金及净值与旧账户逐日一致（浮点核验），其收益不受预算更换影响；共同风险参照诊断重新计算。新三组日期和预算一致，HMM及PPO均使用直接国债Q5、Au99.99，不持有511010或518880。",
        "PPO重新训练，因此新旧差值包含新约束环境下的策略学习变化；不能仅解释为冻结策略的风险层投影变化。全期和年度完整指标、旧新配对值在comparison.csv。",
        "2026年仅至9月；历史评价已查看、单种子、合同现金流研究口径保持。本实验不自动替换保留PPO指针，原v0.5 PDF仍对应旧预算实验。", ""]
    (output/"report.md").write_text("\n".join(text),encoding="utf-8")
    (output/"complete.json").write_text(json.dumps(dict(status="audited_research_unverified",
        script_sha256=digest(Path(__file__)), files={p.name:digest(p) for p in output.iterdir() if p.is_file()}),indent=2),encoding="utf-8")
    print(json.dumps({"budgets":budgets, "new_ppo":new["accounts"]["ppo_cvar"]["full"]}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.summary,args.output)
