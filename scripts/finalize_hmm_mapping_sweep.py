"""Archive all candidate outcomes, keeping infeasible arms out of full-period rankings."""
import argparse
import json
from pathlib import Path

from report_joint_bond_selection import read, digest, verify_files
from run_hmm_mapping_sweep import seal


def run(source, diagnostics, output):
    output.mkdir(parents=True, exist_ok=False)
    result = read(source/"comparison.json")
    findings = read(diagnostics/"findings.json")
    diagnostic_manifest = read(diagnostics/"manifest.json")
    for name, sha in diagnostic_manifest["files"].items():
        assert digest(diagnostics/name) == sha
    for name, sha in read(source/"code.json").items():
        assert digest(Path(__file__).resolve().parents[1]/name) == sha
    outcomes = {}
    for name, anchors in result["protocol"]["candidate_matrix"].items():
        if name in findings:
            assert (source/name/"failed.json").exists() and name not in result["accounts"]
            outcomes[name] = dict(status="infeasible_under_frozen_constraints", anchors=anchors,
                signal=findings[name]["signal"], minimum_turnover=findings[name]["minimum_turnover"],
                completed_decisions=findings[name]["completed_decisions"])
            assert all(c["status"] == 2 for c in findings[name]["independent_lp_checks"])
        else:
            count = verify_files(source/name)
            assert name in result["accounts"]
            outcomes[name] = dict(status="completed_666_days", anchors=anchors, verified_files=count)
    result["candidate_outcomes"] = outcomes
    result["experiment_status"] = "all_five_candidates_attempted_two_completed_three_infeasible"
    (output/"comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"comparison.csv").write_bytes((source/"comparison.csv").read_bytes())
    report = (source/"report.md").read_text(encoding="utf-8")
    intro = ["## 五组新候选的完成情况", "",
        "五组均已尝试：两组完成完整回测，三组在相同的 2024-08-30 信号日因既定约束下不可行停止。失败组不计算全期绩效，不使用截断收益与完整账户排名。", "",
        "| 新候选 | 结果 | 失败时最低目标换手 |", "| --- | --- | ---: |"]
    for name, row in outcomes.items():
        label = "/".join(f"{v:.0%}" for v in row["anchors"])
        if name in findings:
            intro.append(f"| {label} | 50% 换手上限下不可行 | {row['minimum_turnover']:.4%} |")
        else:
            intro.append(f"| {label} | 完成 666 日、142 次调仓 | — |")
    intro += ["", "诊断逐组重现失败前的账户净值和信号序列，并用关闭预处理的 HiGHS 对偶单纯形与内点算法重复检验同一可行性问题，两种算法均返回不可行。最低换手来自保留其余约束、仅最小化换手的线性规划；相应求解矩阵和证书已保存。诊断不执行超出换手限制的订单。", "",
        "失败时，三组持有的国债中落出当期入选集合的权重分别约占账户 44.86%、48.83%、48.54%。当前优化结构要求这些国债目标权重归零；叠加其他调仓后，最低换手超过上限。降低股票偏好增加了防御资产暴露，资产池集中更替时交易需求反而上升。因此，这三组的结果是当前资产池、桶结构及 50% 换手规则下的路径不可行，不等于降低股票仓位本身在金融上不可行。", ""]
    report = report.replace("## 全期比较", "\n".join(intro)+"\n## 全期比较", 1)
    report += "\n## 本轮判断\n\n在已完成的四组账户中，上一轮 100%/75%/50% 的全期夏普最高（1.3307）。100%/80%/55% 的年化收益更高（28.93%），但日 CVaR95 和最大回撤也更高；90%/75%/50% 的日 CVaR95 最低（2.9932%），同时年化收益降至 27.11%，夏普为 1.3077。尚未出现相对上一轮同时提高夏普和降低 CVaR 的完整候选。\n\n建议继续保留 100%/75%/50% 作为该方向的研究参照。三组不可行方案需要另立资产池过渡或执行规则实验，不能通过静默放松换手上限加入本轮公平比较。本轮不追加参数搜索，不更换报告基准。\n"
    (output/"report.md").write_text(report, encoding="utf-8")
    sources = {str(p.resolve()): digest(p) for folder in (source, diagnostics)
               for p in folder.rglob("*") if p.is_file()}
    (output/"sources.json").write_text(json.dumps(dict(files=sources,
        finalizer_sha256=digest(Path(__file__)), diagnostics_sha256=digest(diagnostics/"manifest.json")),
        ensure_ascii=False, indent=2), encoding="utf-8")
    seal(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "diagnostics", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.diagnostics, args.output)
