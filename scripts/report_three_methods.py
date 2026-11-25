"""Audit and report the three common-data accounts without loading training data."""
import argparse
from collections import defaultdict
from datetime import datetime
import csv
import json
from pathlib import Path

import numpy as np

from report_joint_bond_selection import audit_account, digest, read, verify_files


LABELS = {"full_q5": "满仓目标Q5", "hmm_cvar": "HMM-CVaR四资产", "ppo_cvar": "PPO-CVaR国债Q5"}


def extra_metrics(rows, original):
    r = np.array([d["return_net"] for d in rows])
    categories = np.array([d["categories"] for d in rows])
    monthly = defaultdict(list)
    for day in rows:
        monthly[str(day["date"]//100)].append(day["return_net"])
    returns = {m:float(np.prod(1+np.array(v))-1) for m,v in monthly.items()}
    original.update(worst_daily_return=float(r.min()),
        calmar=original["annual_return"]/original["maximum_drawdown"] if original["maximum_drawdown"] else None,
        monthly_win_rate=sum(v>0 for v in returns.values())/len(returns),
        annual_half_turnover=original["annual_gross_turnover"]/2,
        category_min=categories.min(axis=0).tolist(), category_max=categories.max(axis=0).tolist())
    return returns


def build(source, output, *, retrained=False):
    count = verify_files(source)
    if retrained:
        assert read(source/"protocol.json")["ppo_training"] == "fresh_annual_training_same_configuration"
        for year in (2024, 2025, 2026):
            binding = read(source/f"policy-{year}/complete.json")
            assert binding["risk_reference"] == "treasury_q5"
            assert binding["last_training_date"] < binding["first_signal"]
            assert binding["checkpoint_sha256"] == digest(source/f"policy-{year}/checkpoint-20.pt")
    else:
        assert read(source / "ppo-equivalence.json")["status"] == "exact_replay"
    output.mkdir(parents=True, exist_ok=False)
    reports, saved_rows, saved_decisions, monthly = {}, {}, {}, {}
    evidence = read(source / "bond-selection.json")
    selections = {r["signal_date"]:r for r in evidence.values()}
    for label in LABELS:
        account, rows, decisions = audit_account(source/label, read(source/"metrics.json")[label])
        monthly[label] = extra_metrics(rows, account["full"])
        for year, values in account["annual"].items():
            extra_metrics([r for r in rows if r["date"]//10000 == int(year)], values)
        for d in decisions:
            cert = d["target"]["certificate"]
            assert cert["target_turnover"] <= .5+2e-6
            assert cert["turnover_cap"] == .5 and not cert["turnover_relaxed"]
            assert abs(sum(cert["category_weights"])-1) < 2e-6
            if label == "full_q5":
                assert cert["controlled"] is False and not d["bond_basket"]
                assert cert["category_weights"][1:3] == [0., 0.]
            else:
                assert cert["controlled"] is True
                assert len(d["bond_basket"]) == selections[d["signal_date"]]["selected_count"]
        account.update(first_target_categories=decisions[0]["target"]["certificate"]["category_weights"],
            mean_preference=np.mean([d["proposal"] for d in decisions], axis=0).tolist(),
            cvar_constraint=label != "full_q5",
            risk_count_meaning="超参照风险，非违反自身约束" if label == "full_q5" else "超过共同CVaR预算")
        reports[label], saved_rows[label], saved_decisions[label] = account, rows, decisions
    reference = saved_rows["ppo_cvar"]
    ref_steps = saved_decisions["ppo_cvar"]
    for label, rows in saved_rows.items():
        assert [r["date"] for r in rows] == [r["date"] for r in reference]
        np.testing.assert_allclose([r["budget"] for r in rows], [r["budget"] for r in reference], atol=1e-12, rtol=0)
        steps = saved_decisions[label]
        assert [(d["signal_date"],d["cutoff"]) for d in steps] == [(d["signal_date"],d["cutoff"]) for d in ref_steps]
        np.testing.assert_allclose([d["target"]["certificate"]["budget"] for d in steps],
                                   [d["target"]["certificate"]["budget"] for d in ref_steps], atol=1e-12, rtol=0)
    result = dict(status="audited_research_unverified", verified_source_files=count,
        source=str(source.resolve()), source_sha256=digest(source/"complete.json"),
        common_dates=True, common_reference_budgets=True, ppo_exact_replay=not retrained,
        ppo_retrained=retrained,
        protocol=read(source/"protocol.json"), accounts=reports, monthly_returns=monthly)
    (output/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    flat = []
    for label, account in reports.items():
        for period, values in [("full",account["full"]), *account["annual"].items()]:
            row={"method":label,"period":period,**values}
            for field, suffix in (("average_categories","mean"),("category_min","min"),("category_max","max")):
                values4=row.pop(field)
                row.update({f"{c}_{suffix}":v for c,v in zip(("stock","bond","gold","cash"),values4)})
            flat.append(row)
    with (output/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    text=["# 三方法同口径回测报告", "", "2026-11-25 · 三组使用新版股票年度前向评分、同一信息截止与账本口径。评价为2024-01-02至2026-09-30，666日、142次周度调仓，每边5bp。", "",
        "满仓目标Q5保持原选股比例，在共同50%半L1目标换手限制下逐步建仓，不施加CVaR。HMM四资产组采用自动股票偏好及60日债金逆波动建议。PPO复用保留的年度模型。HMM与PPO共用国债Q5、Au99.99、两步CVaR与股票桶优化器。", "",
        "| 方法 | 累计收益 | 年化收益 | 波动 | 夏普 | 日CVaR95 | 最大回撤 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,a in reports.items():
        r=a["full"]
        text.append(f"| {LABELS[label]} | {r['cumulative_return']:.4%} | {r['annual_return']:.4%} | {r['volatility']:.4%} | {r['sharpe']:.6f} | {r['cvar95']:.6%} | {-r['maximum_drawdown']:.4%} |")
    text += ["", "| 方法 | Calmar | 月胜率 | 最差单日 | 年化半双边换手 | 总费用/元 | 未全部成交订单/请求 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,a in reports.items():
        r=a["full"]
        text.append(f"| {LABELS[label]} | {r['calmar']:.4f} | {r['monthly_win_rate']:.2%} | {r['worst_daily_return']:.4%} | {r['annual_half_turnover']:.4f} | {r['fees']:,.2f} | {r['unfilled_orders']}/{r['requested_orders']} |")
    text += ["", "| 方法 | 平均股票 | 平均国债 | 平均黄金 | 平均现金 | 股票最低至最高 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label,a in reports.items():
        r=a["full"]; s,b,g,c=r["average_categories"]
        text.append(f"| {LABELS[label]} | {s:.2%} | {b:.2%} | {g:.2%} | {c:.2%} | {r['category_min'][0]:.2%} 至 {r['category_max'][0]:.2%} |")
    text += ["", "| 年份 | 方法 | 分段收益 | 年化收益 | 波动 | 夏普 | 日CVaR95 | 最大回撤 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for year in ("2024","2025","2026"):
        for label,a in reports.items():
            r=a["annual"][year]
            text.append(f"| {year} | {LABELS[label]} | {r['cumulative_return']:.4%} | {r['annual_return']:.4%} | {r['volatility']:.4%} | {r['sharpe']:.6f} | {r['cvar95']:.6%} | {-r['maximum_drawdown']:.4%} |")
    text += ["", "2026年只到9月。分年回撤在该年重新建立峰值，账户仍跨年连续。日CVaR95以损失为正，按最差5%概率质量计算并分割边界样本；夏普无风险率为0。", "",
        "| 方法 | 目标超参照/142 | 成交后超参照/142 | 日终超参照/666 |", "| --- | ---: | ---: | ---: |"]
    for label,a in reports.items():
        text.append(f"| {LABELS[label]} | {a['target_breaches']} | {a['execution_breaches']} | {a['full']['risk_breach_days']} |")
    text += ["", "满仓组未施加CVaR约束，上表对它仅为共同参照风险诊断。HMM/PPO的风险约束针对决策时情景与预算，实际执行和之后行情仍可能使风险超预算。", "",
        f"全部{count}项运行文件哈希通过；三组账本从数量和现金独立对账，指标从净值重新计算，共同日历及预算逐日一致。PPO的新逐日账本与决策文件均与保留版本逐字节一致。", "",
        "数据和评分一致不等于风险暴露一致。HMM现金偏好为0，PPO自行决定现金偏好，仓位与资产分散均会影响结果。HMM组是本次确认的四资产适配版本，旧冻结股债/N0/C1结果继续保留。", "",
        "历史评价区间已查看，单种子、股票行情业务口径及合同现金流实付未认证，不称盲测、显著因果改善或正式最优晋升。", ""]
    if retrained:
        text = [line.replace("PPO复用保留的年度模型。", "PPO在直接国债Q5风险参照下重新训练三个年度模型，每年度20轮。")
                .replace("PPO的新逐日账本与决策文件均与保留版本逐字节一致。",
                         "PPO新年度模型哈希与首次使用边界核验通过；当前风险参照为HMM股票比例＋当期直接国债Q5等权篮子。")
                for line in text]
    (output/"report.md").write_text("\n".join(text),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
    for label,rows in saved_rows.items():
        dates=pd.to_datetime([str(r["date"]) for r in rows])
        wealth=np.cumprod([1+r["return_net"] for r in rows])
        dd=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1
        name={"full_q5":"Full-Q5 target","hmm_cvar":"HMM-CVaR","ppo_cvar":"PPO-CVaR"}[label]
        axes[0].plot(dates,wealth,label=name)
        axes[1].plot(dates,dd*100,label=name)
        axes[2].plot(dates,[r["categories"][0]*100 for r in rows],label=name,linewidth=1)
    for ax,title in zip(axes,("Net asset value (initial = 1)","Drawdown (%)","Actual stock allocation (%)")):
        ax.set_ylabel(title); ax.grid(alpha=.2); ax.legend(loc="best")
    fig.suptitle("Common-data comparison: 2024-01 to 2026-09, 5 bp per side")
    fig.tight_layout(); fig.savefig(output/"nav-drawdown-stock.png",dpi=160); plt.close(fig)
    (output/"complete.json").write_text(json.dumps(dict(status="audited_research_unverified",
        completed_local=datetime.now().isoformat(),files={p.name:digest(p) for p in output.iterdir() if p.is_file()}),indent=2),encoding="utf-8")
    print(json.dumps({k:v["full"] for k,v in reports.items()},ensure_ascii=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--retrained",action="store_true")
    args=parser.parse_args()
    build(args.source,args.output,retrained=args.retrained)
