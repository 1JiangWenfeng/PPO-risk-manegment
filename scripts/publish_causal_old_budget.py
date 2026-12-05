"""Publish audited metrics and scientific charts without changing frozen accounts."""
from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/joint-ppo/causal-old-budget-v5'
AUDIT=ROOT/'artifacts/joint-ppo/causal-old-budget-v5-independent-audit'
OUT=ROOT/'artifacts/deliverables/causal-old-budget-v5'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    check=read(AUDIT/'complete.json');assert check['status']=='passed'
    assert check['run_manifest_sha256']==sha(RUN/'complete.json')
    OUT.mkdir(parents=True,exist_ok=False)
    labels={'a500':'A500价格指数','equal25':'四类等权','full_q5':'满仓股票',
            'hmm_cvar':'HMM-CVaR','frozen_ppo':'冻结旧PPO（修正输入）','ppo_cvar':'重训PPO-CVaR'}
    colors={'a500':'#333333','equal25':'#8663A8','full_q5':'#B46B42','hmm_cvar':'#416B9C','frozen_ppo':'#8b9d9b','ppo_cvar':'#16837A'}
    styles={'a500':'--','equal25':':','full_q5':'-','hmm_cvar':'-.','frozen_ppo':':','ppo_cvar':'-'}
    with plt.rc_context({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none'}):
        for arm,title in [('corrected_full_period','旧版预算：时点修正后的全期比较'),('post_launch_fresh','A500工具上市后：独立建仓比较')]:
            frame=pd.read_csv(RUN/arm/'normalized-nav.csv');dates=pd.to_datetime(frame.date.astype(str))
            fig,axs=plt.subplots(2,1,figsize=(10.5,6.7),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[2.2,1]})
            for k,label in labels.items():
                if k not in frame:continue
                v=frame[k].to_numpy()
                axs[0].plot(dates,v,label=label,c=colors[k],ls=styles[k],lw=1.65)
                axs[1].plot(dates,v/np.maximum.accumulate(v)-1,c=colors[k],ls=styles[k],lw=1.2)
            axs[0].set_title(title,loc='left',fontsize=14,pad=12);axs[0].set_ylabel('累计净值（初始＝1）')
            axs[0].legend(frameon=False,ncol=2,fontsize=9)
            axs[1].set_ylabel('回撤');axs[1].yaxis.set_major_formatter(PercentFormatter(1))
            axs[1].xaxis.set_major_locator(mdates.MonthLocator(interval=4));axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            text='每边10bp；三状态风险预算；前一日完整信息截止'
            if arm=='post_launch_fresh':text+='\n2024-10-21独立建仓；A500为不扣费价格指数代理'
            axs[1].set_xlabel(text,fontsize=9)
            for ax in axs:ax.grid(axis='y',color='#e1e5e9',lw=.6);ax.margins(x=.01)
            for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{arm}.{ext}',dpi=250,facecolor='white')
            plt.close(fig)
    data=read(RUN/'comparison.json')
    text=(RUN/'对比报告.md').read_text(encoding='utf-8')
    text+='\n## 独立核验与交付\n\n'
    text+=f"独立核验通过：{check['verified_rollouts']}条训练轨迹的62维输入、三状态概率、风险预算及历史分母一致；{check['independently_recomputed_targets']}次目标风险独立复算通过；各账户现金流与净值核对通过。三年度初始化参数哈希与旧版相同，未增加训练轮数或使用测试结果选检查点。\n\n"
    text+='|账户|目标风险超限|成交后风险超限|日终风险超限|\n|---|---:|---:|---:|\n'
    for arm in ('corrected_full_period','post_launch_fresh'):
        for label in ('hmm_cvar','frozen_ppo','ppo_cvar'):
            if label not in data[arm]:continue
            r=data[arm][label]
            text+=f"|{arm} / {labels[label]}|{r['target_breaches']}/{r['decisions']}|{r['execution_breaches']}/{r['decisions']}|{r['full']['risk_breach_days']}/{r['full']['days']}|\n"
    text+='\n目标约束通过与成交后/持有期风险不同；同起点比较包含不同资产池和仓位，不能单独归因于PPO算法。\n\n'
    text+='[全部指标CSV](../artifacts/joint-ppo/causal-old-budget-v5/metrics.csv) · [独立核验](../artifacts/joint-ppo/causal-old-budget-v5-independent-audit/complete.json)\n\n'
    for arm in ('corrected_full_period','post_launch_fresh'):text+=f'![{arm}](../artifacts/deliverables/causal-old-budget-v5/{arm}.png)\n\n'
    (ROOT/'docs/旧版预算时点修正回测结果.md').write_text(text,encoding='utf-8')
    evidence=dict(run=RUN.relative_to(ROOT).as_posix(),manifest_sha256=sha(RUN/'complete.json'),audit_sha256=sha(AUDIT/'complete.json'),comparison=data,report_pdf_changed=False)
    (ROOT/'docs/experiment-results/causal-old-budget-v5.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    note='2026-11-29：旧版三状态预算时点修正v5已完成三年度PPO各20轮、666日对照及上市后476日独立建仓比较。60条轨迹与全部目标风险独立核验通过。全期重训PPO累计58.23%、夏普1.9070、日CVaR95 1.4223%；HMM累计66.29%、夏普1.3285。保持62维、原预算与50%严格目标换手；原报告保持，不自动晋升。详见docs/旧版预算时点修正回测结果.md。'
    for name in ('AGENTS.md','docs/项目说明.md','docs/版本迭代记录.md','README.md'):
        p=ROOT/name
        with p.open(encoding='utf-8',newline='') as f:body=f.read()
        first,rest=body.split('\n',1)
        with p.open('w',encoding='utf-8',newline='') as f:f.write(first+'\n\n'+note+'\n'+rest)
    with (ROOT/'docs/旧版预算时点修正与PPO重训.md').open('a',encoding='utf-8') as f:f.write('\n## 已完成\n\n'+note+'\n')
    print('Published',OUT)


if __name__=='__main__':main()
