"""Fixed five-arm HMM mapping sensitivity, shared data and independent accounts."""
import argparse
import csv
import gc
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from run_hmm_cvar_stock_mapping import (
    REPO, BEGIN, END, CORRECTED, JointMarket, MappedHMM, _inputs, _evaluate,
    read, save_json, digest, status, verify_files, validate_market_sources,
    mapping_evidence, compare, audit_account,
)

CONFIG = REPO/"configs/hmm-cvar-mapping-sweep.json"


def seal(folder):
    save_json(folder/"complete.json", dict(status="completed_research_unverified",
        files={p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
               if p.is_file() and p != folder/"complete.json"}))


def summary(output, accounts, parameters):
    flat = []
    lines = ["# HMM-CVaR 映射参数敏感性实验", "", "2026-11-27 · 2024-01-02 至 2026-09-30 · 666 日、142 次调仓", "",
        "本轮在原版和上一轮的基础上，预先固定五组新候选并逐组运行。各组只调整 HMM 过滤概率到股票偏好的锚点，沿用前一日信息、原红色预警及 75% 上限、原动态风险预算、股票桶优化、国债前 20% 类内等权、Au99.99、每边 5bp、50% 目标换手和 100 万元初始资金。未叠加预算缓冲，无新增模型训练。", "",
        "候选包括相邻的整体降仓梯度、单独降低压力锚点及单独降低低风险锚点。全部参数在本轮回放前冻结，不根据本轮结果追加组合。评价区间已经查看，属于参数敏感性研究，不是独立样本外验证；本轮不自动替换报告中的 HMM 基准。", "",
        "## 全期比较", "", "参数顺序为低风险／正常／压力状态的股票偏好。实际股票仓位还受到风险约束、执行和持仓漂移影响。", "",
        "| 参数 | 累计收益 | 年化收益 | 年化波动 | 夏普 | 日 CVaR95 | 最大回撤幅度 | 平均股票仓位 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, a in accounts.items():
        label = "/".join(f"{v:.0%}" for v in parameters[name])
        r = a["full"]
        lines.append(f"| {label} | {r['cumulative_return']:.2%} | {r['annual_return']:.2%} | {r['volatility']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['average_categories'][0]:.2%} |")
        for period, row in {"full": r, **a["annual"]}.items():
            entry = dict(arm=name, anchors=label, period=period, **row)
            for key in ("average_categories", "category_min", "category_max"):
                entry.update({f"{key}_{asset}": value for asset, value in zip(
                    ("stock", "bond", "gold", "cash"), entry.pop(key))})
            flat.append(entry)
    lines += ["", "## 风险约束与成本", "", "| 参数 | 目标超限 | 成交后超限 | 日终超限 | 年化半双边换手 | 费用/元 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, a in accounts.items():
        r = a["full"]
        label = "/".join(f"{v:.0%}" for v in parameters[name])
        lines.append(f"| {label} | {a['target_breaches']} | {a['execution_breaches']} | {r['risk_breach_days']} | {r['annual_half_turnover']:.2f} | {r['fees']:,.2f} |")
    lines += ["", "日 CVaR95 来自实际扣费日收益；超限次数来自同一历史情景风险与共同动态预算的比较，复核容差为 0.02bp。两者不能混称。", "",
              "## 分年表现", "", "2026 年只覆盖 1—9 月，分年最大回撤按当年净值重新起算，账户跨年连续。", "",
              "| 参数 | 年份 | 区间收益 | 年化收益 | 波动 | 夏普 | 日 CVaR95 | 最大回撤幅度 | 股票仓位 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for year in ("2024", "2025", "2026"):
        for name, a in accounts.items():
            r = a["annual"][year]
            label = "/".join(f"{v:.0%}" for v in parameters[name])
            lines.append(f"| {label} | {year} | {r['cumulative_return']:.2%} | {r['annual_return']:.2%} | {r['volatility']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['average_categories'][0]:.2%} |")
    lines += ["", "## 来源与核验", "", "原版沿用 treasury-reference-v3/hmm_cvar，上一轮沿用 hmm-stock-mapping-v1/mapped，五个新账户位于当前实验目录对应参数子目录。每组均逐次检查信息截止、预算、国债集合和换手条件，并独立重算数量、现金、费用和净值。原账户及上一轮哈希经验证，各组完整账本与比较结果分别封存。", "",
        "本轮变化包含股票风险暴露调整，不能把夏普改善解释为选股模型能力提高。全精度全期与分年数据见 comparison.json 和 comparison.csv；各组 mapping-evidence.json 保存过滤概率、预警状态、偏好与共同预算。"]
    save_json(output/"comparison.json", dict(status="audited_research_unverified", accounts=accounts,
                                              parameters=parameters, protocol=read(CONFIG)))
    with (output/"comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(output):
    config = read(CONFIG)
    common = read(REPO/config["common_mapping_config"])
    baseline, prior = REPO/config["baseline_run"], REPO/config["previous_mapping_run"]
    assert config["evaluation_dates"] == common["evaluation_dates"] == [BEGIN, END]
    assert config["red_alert_cap"] == common["red_alert_stock_cap"] == .75
    assert config["budget_buffer"] == common["cvar_buffer"] == 0
    assert len(config["candidate_matrix"]) == 5
    for anchors in config["candidate_matrix"].values():
        assert 0 <= anchors[2] <= anchors[1] <= anchors[0] <= 1
        assert np.all(np.asarray(anchors) <= common["original_anchors"])
    resources = dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                     free_disk_gib=psutil.disk_usage(str(REPO)).free/2**30)
    save_json(output/"resources.json", resources)
    if resources["free_disk_gib"] < 3:
        raise RuntimeError("RESOURCE_BLOCKED: disk below 3 GiB")
    status(output, "verify_common_sources")
    verified = {"original": verify_files(baseline), "previous": verify_files(prior)}
    code = read(prior/"code.json")
    for name, sha in code.items():
        assert digest(REPO/name) == sha, name
    for p in (CONFIG, Path(__file__).resolve()):
        code[p.relative_to(REPO).as_posix()] = digest(p)
    save_json(output/"code.json", code)
    save_json(output/"protocol.json", dict(**config, common=common, verified_files=verified,
        source_manifests={str(p.relative_to(REPO)): digest(p/"complete.json") for p in (baseline, prior)}))
    assert validate_market_sources() == read(baseline/"market-source-check.json")
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/"数据/02_国债资产.zip",
                                       REPO.parent/"数据/03_黄金资产.zip", "q5", load_etf=False)
    assert inputs == read(baseline/"inputs.json") == read(prior/"inputs.json")
    assert bonds.selection_evidence == {int(k): v for k, v in read(baseline/"bond-selection.json").items()}
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True, risk_reference="treasury_q5")
    save_json(output/"inputs.json", inputs)
    old = read(prior/"comparison.json")["accounts"]
    audit_account(prior/"mapped", read(prior/"metrics.json")["mapped"])
    accounts = {"original": old["original"], "m100_75_50": old["mapped"]}
    parameters = {"original": common["original_anchors"], "m100_75_50": common["candidate_anchors"]}
    failures = {}
    for name, anchors in config["candidate_matrix"].items():
        folder = output/name
        folder.mkdir()
        protocol = dict(common, id=name, candidate_anchors=anchors)
        save_json(folder/"protocol.json", protocol)
        status(output, "evaluate", arm=name, anchors=anchors, completed=len(accounts)-2, total=5)
        try:
            evidence = mapping_evidence(market, baseline, protocol)
            save_json(folder/"mapping-evidence.json", evidence)
            def environment(*args, **kwargs):
                return MappedHMM(*args, anchors=anchors, red_cap=.75, **kwargs)
            metrics = _evaluate(market, folder/"mapped", environment_type=environment)
            save_json(folder/"metrics.json", {"mapped": metrics})
            result = compare(folder, baseline, metrics, evidence)
            accounts[name], parameters[name] = result["mapped"], anchors
            seal(folder)
            status(output, "arm_completed", arm=name, sharpe=metrics["full"]["sharpe"],
                   cvar95=metrics["full"]["cvar95"], completed=len(accounts)-2, total=5)
        except Exception as exc:
            failures[name] = repr(exc)
            save_json(folder/"failed.json", dict(reason=repr(exc), local_time=datetime.now().isoformat()))
            status(output, "arm_failed", arm=name, reason=repr(exc))
        gc.collect()
    summary(output, accounts, parameters)
    for name, sha in code.items():
        assert digest(REPO/name) == sha, name
    if failures:
        raise RuntimeError(f"Incomplete matrix; retained failures: {failures}")
    status(output, "completed_research_unverified", new_accounts=5, compared_accounts=7)
    seal(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(output)
    except Exception as exc:
        save_json(output/"failed.json", dict(reason=repr(exc), local_time=datetime.now().isoformat()))
        raise
