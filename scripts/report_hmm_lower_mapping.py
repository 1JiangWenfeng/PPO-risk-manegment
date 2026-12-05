"""Audit and summarize lower-stock mapping candidates, including rejected paths."""
import argparse
import json
from pathlib import Path

from report_joint_bond_selection import read, digest, verify_files
from run_hmm_mapping_sweep import seal, REPO


def build(source, diagnostics, output):
    output.mkdir(parents=True, exist_ok=False)
    result = read(source/"comparison.json")
    findings = read(diagnostics/"findings.json")
    for name, sha in read(source/"code.json").items():
        assert digest(REPO/name) == sha, name
    for name, sha in read(source/"launcher.json").items():
        assert digest(Path(name)) == sha, name
    for name, sha in read(diagnostics/"manifest.json")["files"].items():
        assert digest(diagnostics/name) == sha, name
    outcomes = {}
    lines = ["# HMM-CVaR 更低股票偏好参数实验", "", "2026-11-27", "",
        "本轮由用户授权测试更低股票偏好，回放前固定五组参数。映射仍使用信号日前一日的 HMM 过滤概率；原预警规则、75% 红色上限、原动态风险预算、50% 半双边目标换手上限、每边 5bp、股票桶、国债前 20% 类内等权、Au99.99 和现金账户保持不变。不叠加预算缓冲，不重训模型。", "",
        "评价目标为 2024-01-02 至 2026-09-30，共 666 日、142 次调仓。参数为股票配置偏好，实际仓位受到风险优化和执行约束。该区间已被查看，本轮属于非盲参数敏感性实验。", "",
        "## 五组新候选", "", "参数顺序：低风险／正常／压力。", "",
        "| 参数 | 完成情况 | 首次不可行信号日 | 已完成决策 | 最低所需换手 |",
        "| --- | --- | --- | ---: | ---: |"]
    for name, anchors in result["protocol"]["candidate_matrix"].items():
        label = "/".join(f"{v:.0%}" for v in anchors)
        if name in findings:
            f = findings[name]
            assert (source/name/"failed.json").exists() and name not in result["accounts"]
            assert len(f["independent_lp_checks"]) == 2
            assert all(c["status"] == 2 for c in f["independent_lp_checks"])
            outcomes[name] = dict(status="infeasible_under_frozen_constraints", anchors=anchors,
                signal=f["signal"], completed_decisions=f["completed_decisions"],
                minimum_turnover=f["minimum_turnover"],
                excluded_bond_weight=f["old_bonds_outside_selection_weight"])
            lines.append(f"| {label} | 换手约束下不可行 | {f['signal']} | {f['completed_decisions']} | {f['minimum_turnover']:.4%} |")
        else:
            count = verify_files(source/name)
            assert name in result["accounts"]
            outcomes[name] = dict(status="completed_666_days", anchors=anchors, verified_files=count)
            lines.append(f"| {label} | 完成全期 | — | 142 | — |")
    completed = sum(v["status"] == "completed_666_days" for v in outcomes.values())
    lines += ["", f"五组均已尝试，{completed} 组完成全期，{5-completed} 组不可行。失败组不计算全期夏普、收益或 CVaR，不以截断绩效参与排名。", "",
        "## 完整账户的同口径比较", "", "| 参数 | 年化收益 | 年化波动 | 夏普 | 日 CVaR95 | 最大回撤幅度 | 平均股票仓位 | 成交后超限 | 日终超限 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, a in result["accounts"].items():
        label = "/".join(f"{v:.0%}" for v in result["parameters"][name])
        r = a["full"]
        lines.append(f"| {label} | {r['annual_return']:.2%} | {r['volatility']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['average_categories'][0]:.2%} | {a['execution_breaches']} | {r['risk_breach_days']} |")
    lines += ["", "原版为 100%/85%/60%，上一轮参照为 100%/75%/50%，均复用已封存完整账户。日 CVaR95 从实际扣费收益计算；超限为历史情景风险超过共同动态预算，容差 0.02bp。", "",
        "## 分年指标", "", "2026 年只覆盖至 9 月。", "",
        "| 参数 | 年份 | 区间收益 | 夏普 | 日 CVaR95 | 最大回撤幅度 |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, a in result["accounts"].items():
        label = "/".join(f"{v:.0%}" for v in result["parameters"][name])
        for year, r in a["annual"].items():
            lines.append(f"| {label} | {year} | {r['cumulative_return']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} |")
    lines += ["", "## 不可行性复核", "",
        "诊断在独立进程重放失败前的同一账户，核对信号序列及净值。对首次不可行时的约束矩阵，关闭预处理，分别用 HiGHS 对偶单纯形与内点算法复核；只有两者均确认不可行，才记录为约束冲突。最低换手由保持其他约束的线性规划计算，未执行超过 50% 的目标订单。", "",
        "| 失败参数 | 失败前股票仓位 | 国债仓位 | 落出当期集合的旧国债占净值 |",
        "| --- | ---: | ---: | ---: |"]
    for name, f in findings.items():
        label = "/".join(f"{v:.0%}" for v in outcomes[name]["anchors"])
        lines.append(f"| {label} | {f['prior_categories'][0]:.2%} | {f['prior_categories'][1]:.2%} | {f['old_bonds_outside_selection_weight']:.2%} |")
    lines += ["", "现有优化结构要求未入选国债的目标权重归零。股票偏好下降使防御资产暴露增加，国债集合较大幅度更替时，旧债退出与新配置可能共同超过换手上限。这是当前资产池和交易约束下的路径可行性问题，不能据此判断低股票仓位的投资效果。", "",
        "## 保留规则", "", "保留全部候选、失败日志、约束矩阵、诊断证书和完成账户。未更改风险预算或放松换手，未更新课程报告基准。若需要继续测试被阻断的低仓位组合，应单独定义国债资产池过渡或换手规则，并同步重跑对照；不能将其混入本轮只改映射的实验。"]
    lines += ["", "## 与上一轮参照的变化", ""]
    reference = result["accounts"]["m100_75_50"]["full"]
    for name in outcomes:
        if name not in result["accounts"]:
            continue
        row = result["accounts"][name]["full"]
        label = "/".join(f"{v:.0%}" for v in outcomes[name]["anchors"])
        lines.append(f"{label}：夏普变化 {row['sharpe']-reference['sharpe']:+.4f}，日 CVaR95 相对下降 {(1-row['cvar95']/reference['cvar95']):.2%}；年化收益变化 {(row['annual_return']-reference['annual_return'])*100:+.2f} 个百分点，平均股票仓位变化 {(row['average_categories'][0]-reference['average_categories'][0])*100:+.2f} 个百分点。")
    lines += ["", "降低股票偏好改变了资产风险暴露，改善不能独立归因于选股能力。应同时看收益让渡、分年夏普和尾部风险，不能仅凭全期夏普的小幅变化认定稳定优越。"]
    result["candidate_outcomes"] = outcomes
    result["experiment_outcome"] = dict(attempted=5, completed=completed, infeasible=5-completed)
    (output/"comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"comparison.csv").write_bytes((source/"comparison.csv").read_bytes())
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    sources = {str(p.resolve()): digest(p) for folder in (source, diagnostics)
               for p in folder.rglob("*") if p.is_file()}
    (output/"sources.json").write_text(json.dumps(dict(files=sources,
        reporting_script_sha256=digest(Path(__file__))), ensure_ascii=False, indent=2), encoding="utf-8")
    seal(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "diagnostics", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.diagnostics, args.output)
