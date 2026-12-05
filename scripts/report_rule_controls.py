"""Read-only figures and interpretation for the common-pool rule experiment."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'artifacts/joint-ppo/report-same-pool-rule-controls-v4'
OUTPUT=ROOT/'artifacts/joint-ppo/report-same-pool-rule-controls-analysis-v1'
LABELS={'ppo':'PPO-CVaR','fixed25':'固定等权偏好＋CVaR','inverse_vol':'逆波动偏好＋CVaR','risk_parity':'风险平价偏好＋CVaR'}

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    OUTPUT.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((SOURCE/'complete.json').read_text('utf-8'))
    assert not manifest['failed'] and len(manifest['successful'])==4
    for name,expected in manifest['files'].items():assert sha(SOURCE/name)==expected,name
    results=json.loads((SOURCE/'results.json').read_text('utf-8'))
    colors=['#087f73','#8063a9','#2866a3','#aa631d']
    styles=['-','--','-.',':']
    style={'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#77818b',
        'axes.labelcolor':'#26313c','xtick.color':'#4c5966','ytick.color':'#4c5966',
        'grid.color':'#dfe5ea','grid.linewidth':.6,'pdf.fonttype':42,
        'savefig.facecolor':'white'}
    curves={};exports=[]
    with plt.rc_context(style):
        fig,axes=plt.subplots(2,1,figsize=(10,6.5),sharex=True,gridspec_kw={'height_ratios':[1.6,1]})
        for (arm,label),color,linestyle in zip(LABELS.items(),colors,styles):
            table=pd.read_csv(SOURCE/f'{arm}-daily.csv')
            assert len(table)==666 and not table.isna().any().any()
            dates=pd.to_datetime(table.date.astype(str),format='%Y%m%d')
            nav=np.r_[1.,np.cumprod(1+table.return_net.to_numpy())]
            days=pd.DatetimeIndex([pd.Timestamp('2023-12-29'),*dates])
            drawdown=nav/np.maximum.accumulate(nav)-1
            np.testing.assert_allclose(nav[-1]-1,results[arm]['full']['cumulative_return'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(-drawdown.min(),results[arm]['full']['maximum_drawdown'],atol=1e-12,rtol=0)
            axes[0].plot(days,nav,label=label,color=color,ls=linestyle,lw=1.7)
            axes[1].plot(days,drawdown,color=color,ls=linestyle,lw=1.5)
            curves[arm]=nav
        axes[0].set_ylabel('累计净值（起点＝1）')
        axes[1].set_ylabel('相对历史高点的回撤')
        axes[1].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        axes[0].set_title('(a) 净值',loc='left',fontsize=11,pad=10)
        axes[1].set_title('(b) 回撤',loc='left',fontsize=11,pad=10)
        axes[0].axhline(1,color='#939da5',lw=.7,zorder=0)
        axes[1].axhline(0,color='#939da5',lw=.7,zorder=0)
        for ax in axes:
            ax.grid(axis='y');ax.set_axisbelow(True);ax.margins(x=.01)
        axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.53,.995))
        fig.subplots_adjust(left=.105,right=.98,top=.86,bottom=.115,hspace=.25)
        fig.text(.105,.035,'2024-01-02—2026-09-30｜共同资产池与风控｜每边10bp｜各规则均经CVaR层调整',fontsize=9,color='#53616e')
        for extension in ['png','pdf']:
            path=OUTPUT/f'净值与回撤对比.{extension}';fig.savefig(path,dpi=300);exports.append(path)
        plt.close(fig)
    df=pd.DataFrame({'date':days.strftime('%Y-%m-%d'),**curves});df.to_csv(OUTPUT/'figure-data.csv',index=False,encoding='utf-8-sig')
    with Image.open(exports[0]) as image:
        metadata=dict(pixels=image.size,mode=image.mode,dpi=image.info.get('dpi'))
        assert image.size==(3000,1950)
    audit={arm:{k:results[arm][k] for k in ('max_ledger_residual','target_breaches','execution_breaches','decisions')} for arm in results}
    (OUTPUT/'audit-summary.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    note='''# 同资产池配置对照：结果解读

来源为`../report-same-pool-rule-controls-v4`，四组完整覆盖666个交易日。三规则账户新回放，报告PPO冻结账户重新独立核验；不重训、不修改报告。

PPO年化收益18.89%、夏普1.9176，优于固定等权偏好的17.70%、1.6083；日CVaR95由1.6252%降至1.4015%，最大回撤由12.50%降至12.08%。这是本段历史中对固定等权的改善，不能据此认定长期稳定超额收益。

逆波动和风险平价的夏普为2.3407、2.3620，均高于PPO，日CVaR95为0.5501%、0.5159%，最大回撤为4.26%、3.76%。两者年化收益9.31%、8.79%，明显低于PPO。它们平均股票只有约6.8%，国债约62%—63%；PPO平均股票21.39%、国债30.75%、黄金25.74%。因此PPO以更大的实际风险换取了更高收益，不能说在所有评价指标上都更好。

分年上，PPO在2025年的夏普高于两种低波动规则；2024年和2026年前九个月则较低。2026年不是完整年度。各年收益需区分累计值与年化值。

共同约束不是共同风险水平。固定规则、逆波动和风险平价均先形成四类偏好，再经过同一个CVaR和股票桶优化器。现金25%只是偏好，最终仓位可以偏离25%。未使用未来平均仓位或全期波动率来设置规则，不进行回测后放大杠杆。

本轮沿用报告ten-bp-v4及其已识别的旧版时点限制，不能称为无前视偏差认证。原D盘缓存目录缺失，改为只读使用E盘逐字节匹配的10项直接输入；源账户与代码保持。共同候选池、142次目标预算、666个日度预算和10bp扣费已核验，四组目标和成交后超限均为0。独立账本最大误差均小于0.0001元容差。

当前PPO为原20轮、种子42的报告账户，不代表多随机种子均值。若重点是夏普和尾部损失，本轮低波动规则更强；若同时重视较高收益，PPO有其价值。后续应在修正时点的统一引擎中进行同一前向风险目标的比较，并检验多个种子的差异；此建议不代表已执行。

## 图形说明与出处

图形用于团队讨论，不绑定具体期刊。使用全部逐日净收益连乘，无平滑、无删点、无插值；起点设为1，含实际研究扣费。回撤以包含起始净值1的历史最高净值计算。曲线为一次历史路径，不附加不适用的独立样本置信区间。PNG为3000×1950像素，另有矢量PDF；绘图数据、代码和来源哈希一并保留。

绘图采用本地`scientific-visualization`技能1.4的证据与图形检查流程。软件参考：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. https://doi.org/10.48550/arXiv.2609.00065 （2026-12-01核对arXiv最新记录为v2）。
'''
    (OUTPUT/'结果解读.md').write_text(note,encoding='utf-8')
    proof=dict(source_manifest_sha256=sha(SOURCE/'complete.json'),script_sha256=sha(Path(__file__)),
        metadata=metadata,matplotlib_version=matplotlib.__version__,
        transforms=['cumprod(1+daily_net_return)','drawdown=nav/cummax(nav)-1'],
        omitted_observations=0,smoothing=False,source_files={p.name:sha(p) for p in SOURCE.glob('*-daily.csv')},
        files={p.name:sha(p) for p in OUTPUT.iterdir() if p.is_file()})
    (OUTPUT/'figure-manifest.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))

if __name__=='__main__':main()
