"""Render a compact Sharpe/CVaR comparison from audited sensitivity results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_joint_bond_selection import read, digest, verify_files


def render(source, destination):
    count = verify_files(source)
    data = read(source/"comparison.json")
    names = list(data["accounts"])
    labels = [" / ".join(f"{v*100:.0f}" for v in data["parameters"][name]) for name in names]
    labels[0] += "（原版）"
    labels[1] += "（上一轮）"
    values = [[data["accounts"][name]["full"][key]*scale for name in names]
              for key, scale in (("sharpe", 1), ("cvar95", 100))]
    colors = ["#7A8794", "#477BA2"] + ["#428C81"]*5
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#BAC3CB", "text.color": "#243748", "axes.labelcolor": "#526471",
        "axes.unicode_minus": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), sharey=True)
    y = np.arange(len(names))
    for ax, series, title in zip(axes, values, ("夏普比率（越高越好）", "实现日 CVaR95 / %（越低越好）")):
        ax.barh(y, series, color=colors, height=.57)
        ax.set_title(title, loc="left", fontsize=11, pad=14)
        ax.set_xlim(0, max(series)*1.18)
        ax.grid(axis="x", color="#E7EBEE", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for i, value in enumerate(series):
            ax.text(value+max(series)*.025, i, f"{value:.4f}", va="center", fontsize=9)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.suptitle("HMM 股票偏好映射：已完成方案的历史对照", fontsize=14, x=.03, ha="left")
    fig.text(.03, .025, "锚点顺序：低风险 / 正常 / 压力（%）  ·  2024-01 至 2026-09  ·  共同风险预算、每边 5bp  ·  非盲敏感性实验", fontsize=9, color="#60717F")
    fig.tight_layout(rect=(0, .07, 1, .94), w_pad=3)
    destination.mkdir(parents=True, exist_ok=False)
    for extension in ("png", "pdf"):
        fig.savefig(destination/f"mapping-comparison.{extension}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    import json
    (destination/"manifest.json").write_text(json.dumps(dict(
        source=str(source.resolve()), source_manifest_sha256=digest(source/"complete.json"),
        verified_files=count, script_sha256=digest(Path(__file__)),
        files={p.name: digest(p) for p in destination.iterdir() if p.is_file()}), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.source, args.output)
