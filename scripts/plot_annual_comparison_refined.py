"""Redraw report Figure 5 from the frozen annual comparison."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/joint-ppo/a500-five-methods-v1'
DEST = ROOT / 'artifacts/figures/分年表现柱状图'
STEM = '分年表现_美化版'
YEARS = ('2024', '2025', '2026')
SERIES = (
    ('a500', 'A500 指数', '#E7EAEE', '#596571', '///'),
    ('equal25', '四类等权', '#A394B9', '#6D5B86', ''),
    ('full_q5', '满仓股票', '#C17D54', '#9D5834', ''),
    ('hmm_cvar', 'HMM-CVaR', '#5279A1', '#325678', ''),
    ('ppo_cvar', 'PPO-CVaR', '#24897F', '#116D64', ''),
)
PANELS = (
    ('sharpe', '(a)  夏普比率', 1, (-.55, 3.95), tuple(i / 2 for i in range(-1, 8)), '{x:g}'),
    ('cvar95', r'(b)  实现日 CVaR$_{0.95}$ (%)', 100, (0, 7.35), range(8), '{x:g}'),
    ('cumulative_return', '(c)  累计收益 (%)', 100, (-8, 69), range(0, 61, 15), '{x:g}'),
)


def main():
    source = RUN / 'comparison.json'
    source_bytes = source.read_bytes()
    source_digest = sha256(source_bytes).hexdigest()
    manifest = json.loads((RUN/'complete.json').read_text(encoding='utf-8'))
    assert source_digest == manifest['files']['comparison.json']
    results = json.loads(source_bytes)
    assert all(results[key]['annual']['2026']['end'] == 20260930 for key, *_ in SERIES)
    DEST.mkdir(parents=True, exist_ok=True)

    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    style = {
        'font.family': font_manager.FontProperties(fname=font).get_name(),
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42, 'svg.fonttype': 'path',
        'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.spines.bottom': False,
        'axes.unicode_minus': True, 'text.color': '#243446',
        'xtick.color': '#34465A', 'ytick.color': '#46576A', 'hatch.linewidth': .55,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.12))
        fig.subplots_adjust(left=.061, right=.995, bottom=.215, top=.78, wspace=.19)
        for ax, (field, title, scale, limits, ticks, fmt) in zip(axes, PANELS):
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color='#DDE5EB', linewidth=.55)
            for i, (key, label, fill, outline, hatch) in enumerate(SERIES):
                values = [results[key]['annual'][year][field] * scale for year in YEARS]
                positions = [group + (i-2)*.14 for group in range(len(YEARS))]
                bars = ax.bar(positions, values, width=.126, bottom=0, color=fill,
                              edgecolor=outline, linewidth=.38, hatch=hatch, label=label)
                assert [bar.get_height() for bar in bars] == values
                assert all(limits[0] <= value <= limits[1] for value in values)
            ax.axhline(0, color='#657688', linewidth=.7)
            ax.set(xlim=(-.46,2.46), ylim=limits, xticks=range(len(YEARS)),
                   xticklabels=['2024','2025','2026*'])
            ax.yaxis.set_major_locator(FixedLocator(list(ticks)))
            ax.yaxis.set_major_formatter(StrMethodFormatter(fmt))
            ax.tick_params(axis='x', length=0, pad=5, labelsize=8)
            ax.tick_params(axis='y', length=0, pad=5, labelsize=7.5)
            ax.set_title(title, loc='left', pad=9, fontsize=10, fontweight='bold')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, loc='upper center', bbox_to_anchor=(.5,.985),
                   frameon=False, handlelength=1.4, handleheight=.9, columnspacing=1.55, fontsize=9)
        fig.text(.061,.055,'* 2026 年截至 9 月 30 日。A500 为不扣费的价格指数。四组策略每边扣除 10 bp。',
                 color='#46576A', fontsize=7.5)
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(DEST / f'{STEM}.{ext}', dpi=320, facecolor='white')
        plt.close(fig)

    with (DEST/'柱状图数据.csv').open('w', encoding='utf-8-sig', newline='') as file:
        rows = csv.writer(file)
        rows.writerow(['年度', '策略', '夏普比率', '日CVaR95 (%)', '累计收益 (%)'])
        for year in YEARS:
            for key, label, *_ in SERIES:
                metrics = results[key]['annual'][year]
                rows.writerow([year, label, metrics['sharpe'], metrics['cvar95']*100,
                               metrics['cumulative_return']*100])
    (DEST/'figure-provenance.json').write_text(json.dumps({
        'source': source.relative_to(ROOT).as_posix(), 'source_sha256': source_digest,
        'matplotlib': matplotlib.__version__, 'size_inches': [7.5,3.12], 'png_dpi': 320,
        'years': YEARS, 'series': [key for key, *_ in SERIES],
        'scaling': 'CVaR and return multiplied by 100 to display percent',
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(DEST)


if __name__ == '__main__':
    main()
