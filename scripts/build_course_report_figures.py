"""Create report figures/tables from frozen accounts; no training or new backtest."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'docs/reports/multiasset-risk-draft-v1'
FIG = OUT/'figures'
FIG.mkdir(parents=True, exist_ok=True)
SRC = ROOT/'artifacts/joint-ppo/report-three-methods-v1'
SUMMARY = ROOT/'artifacts/joint-ppo/report-three-methods-v1-summary/comparison.json'
report = json.loads(SUMMARY.read_text(encoding='utf-8'))
labels = {'full_q5':'满仓目标Q5', 'hmm_cvar':'HMM-CVaR', 'ppo_cvar':'PPO-CVaR'}
colors = ['#ad6745','#416b93','#208575']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':190})
data={}
fingerprints={}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for n,h in json.loads((SRC/'complete.json').read_text())['files'].items():
    assert sha(SRC/n)==h,n
fingerprints[str(SUMMARY.relative_to(ROOT))]=sha(SUMMARY)
for k in labels:
    p=SRC/k/'ledger.jsonl'
    rows=[]
    with p.open(encoding='utf-8') as f:
        for line in f:
            d=json.loads(line)
            rows.append({a:d[a] for a in ('date','nav','return_net','categories','current_cvar','budget','fee')})
    data[k]=pd.DataFrame(rows)
    data[k]['time']=pd.to_datetime(data[k].date.astype(str))
    assert len(rows)==666
    np.testing.assert_allclose(rows[-1]['nav']/1e6-1,report['accounts'][k]['full']['cumulative_return'],atol=1e-10)
    fingerprints[str(p.relative_to(ROOT))]=sha(p)
def save(fig,name):
    fig.tight_layout(pad=1.3)
    fig.savefig(FIG/(name+'.png'),facecolor='white',bbox_inches='tight')
    plt.close(fig)
def box(ax,x,y,w,h,text,color='#eaf1f6',fs=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015',fc=color,ec='#8ba0af',lw=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#607785',lw=1.4))

fig,ax=plt.subplots(figsize=(10.5,5.6));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for x,t in zip((.03,.365,.70),('股票年度前向评分\nQ5名单与五桶结构','国债LambdaRank评分\nQ5筛选、类内等权','Au99.99现货与现金\n黄金单资产、现金结转')):
    box(ax,x,.78,.27,.16,t)
    arrow(ax,(x+.135,.77),(.5,.64))
box(ax,.22,.47,.56,.17,'市场、候选篮子、HMM及账户状态\nPPO：输出股／债／金／现金四类偏好','#e3f0eb')
arrow(ax,(.5,.46),(.5,.39))
box(ax,.12,.23,.76,.16,'两步风险优化：先确定类别总权重，再优化股票桶\nCVaR95预算＋换手上限＋单股约束','#faf0df')
arrow(ax,(.5,.22),(.5,.16))
box(ax,.12,.01,.76,.14,'逐笔执行与数量现金账本 → 日终净值、回撤与风险反馈')
save(fig,'architecture')

fig,ax=plt.subplots(figsize=(10.5,2.8));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for x,t in zip((.025,.275,.525,.775),('t−1：信息截止\n行情、场景及账户','t：周度信号\n偏好、约束、订单','t+1：共同交易日\n模拟成交并扣费','持有期：逐日结转\n估值、现金流、复核')):
    box(ax,x,.30,.20,.46,t,fs=10)
for x in (.225,.475,.725):arrow(ax,(x,.53),(x+.048,.53))
ax.text(.5,.08,'订单数量按t−1估值冻结；实际价格变化和未成交会使持仓偏离目标。',ha='center',fontsize=10)
save(fig,'timeline')

fig,ax=plt.subplots(figsize=(10.5,3.4));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
box(ax,.015,.37,.18,.30,'状态向量\n训练段标准化')
box(ax,.28,.62,.31,.24,'Actor：64 → 64 → 3\nTanh；高斯动作', '#e3f0eb')
box(ax,.28,.13,.31,.24,'Critic：64 → 64 → 1\nTanh；状态价值')
box(ax,.70,.62,.28,.24,'追加现金基准logit 0\nSoftmax → 四类偏好', '#faf0df')
box(ax,.70,.13,.28,.24,'回报与优势估计\nPPO裁剪更新')
for a,b in [((.20,.55),(.275,.74)),((.20,.45),(.275,.25)),((.60,.74),(.69,.74)),((.60,.25),(.69,.25))]:arrow(ax,a,b)
save(fig,'network')

fig,axs=plt.subplots(2,1,figsize=(10.5,6.2),sharex=True)
for (k,d),c in zip(data.items(),colors):
    nav=d.nav.to_numpy()/1e6;dd=nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1
    axs[0].plot(d.time,nav,label=labels[k],c=c,lw=1.5)
    axs[1].plot(d.time,dd*100,c=c,lw=1.2)
for ax in axs:ax.grid(alpha=.18)
axs[0].set_ylabel('累计净值（初始=1）');axs[0].legend(ncol=3,loc='upper left')
axs[1].set_ylabel('相对历史峰值回撤（%）');save(fig,'nav_drawdown')

fig,axs=plt.subplots(3,1,figsize=(10.5,6.8),sharex=True)
catcolors=['#456f95','#9ebca5','#d7ae53','#d8dce2']
for ax,(k,d) in zip(axs,data.items()):
    ax.stackplot(d.time,np.array(d.categories.tolist()).T*100,colors=catcolors,labels=['股票','国债','黄金','现金'])
    ax.set_ylim(0,100);ax.set_ylabel(labels[k]+'\n仓位（%）');ax.grid(alpha=.1)
axs[0].legend(ncol=4,loc='upper right',fontsize=9);save(fig,'weights')

fig,axs=plt.subplots(1,3,figsize=(10.5,3.5))
for ax,field,title,scale in zip(axs,['sharpe','cvar95','cumulative_return'],['分年夏普','分年日CVaR95（%）','分年累计收益（%）'],[1,100,100]):
    x=np.arange(3)
    for j,(k,c) in enumerate(zip(labels,colors)):
        vals=[report['accounts'][k]['annual'][y][field]*scale for y in ['2024','2025','2026']]
        ax.bar(x+(j-1)*.24,vals,width=.23,color=c,label=labels[k])
    ax.set_xticks(x,['2024','2025','2026至9月']);ax.set_title(title);ax.grid(axis='y',alpha=.15)
axs[0].legend(fontsize=8);save(fig,'annual')

fig,axs=plt.subplots(1,2,figsize=(10.5,4))
for (k,d),c in zip(data.items(),colors):
    returns=np.sort(d.return_net.to_numpy())*100
    probability=(np.arange(len(returns))+.5)/len(returns)*100
    axs[0].plot(probability,returns,c=c,label=labels[k]);axs[0].set_xlim(0,10)
    a=report['accounts'][k]['full']
    axs[1].scatter(a['volatility']*100,a['annual_return']*100,color=c,s=95)
    axs[1].annotate(labels[k],(a['volatility']*100,a['annual_return']*100),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
axs[0].axvline(5,color='#999999',ls='--',lw=.8);axs[0].set(xlabel='经验分位数（%）',ylabel='净日收益（%）',title='收益分布的左尾');axs[0].legend(fontsize=9)
axs[1].set(xlabel='年化波动率（%）',ylabel='年化收益（%）',title='收益与风险的取舍',xlim=(6,37),ylim=(12,39))
for ax in axs:ax.grid(alpha=.15)
save(fig,'tail_risk_return')

fig,axs=plt.subplots(2,1,figsize=(10.5,5.8),sharex=True)
for ax,k in zip(axs,['hmm_cvar','ppo_cvar']):
    d=data[k];ax.plot(d.time,d.budget*100,c='#969696',lw=1,label='共同动态预算')
    ax.plot(d.time,d.current_cvar*100,c=colors[list(labels).index(k)],lw=1,label='日终持仓情景CVaR')
    ax.set_ylabel(labels[k]+'\n情景损失（%）');ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.15)
save(fig,'risk_budget')

months=sorted(report['monthly_returns']['ppo_cvar'])
arr=np.array([[report['monthly_returns'][k][m]*100 for m in months] for k in labels])
fig,ax=plt.subplots(figsize=(10.5,2.8));v=max(abs(arr.min()),abs(arr.max()))
im=ax.imshow(arr,cmap='RdYlGn',vmin=-v,vmax=v,aspect='auto')
ax.set_yticks(range(3),labels.values());ax.set_xticks(range(len(months)),[m[:4]+'-'+m[4:] for m in months],rotation=90,fontsize=7)
fig.colorbar(im,ax=ax,label='月收益（%）',shrink=.75);save(fig,'monthly')

def table(name,heads,rows):
    lines=[r'\begin{center}\small',r'\renewcommand{\arraystretch}{1.35}',r'\begin{tabular}{'+'l'+'r'*(len(heads)-1)+'}',r'\hline',' & '.join(heads)+r' \\ \hline']
    lines += [' & '.join(map(str,r))+r' \\' for r in rows]
    lines += [r'\hline\end{tabular}\end{center}']
    (OUT/(name+'.tex')).write_text('\n'.join(lines),encoding='utf-8')
pct=lambda x:f'{100*x:.2f}\\%'
table('main_table',['方法','年化收益','波动率','夏普','日CVaR95','最大回撤'],[
 [labels[k],pct(a['annual_return']),pct(a['volatility']),f"{a['sharpe']:.4f}",pct(a['cvar95']),pct(-a['maximum_drawdown'])]
 for k in labels for a in [report['accounts'][k]['full']]])
table('annual_table',['期间 / 方法','累计收益','夏普','日CVaR95','最大回撤'],[
 [y+('至9月' if y=='2026' else '')+' / '+labels[k],pct(a['cumulative_return']),f"{a['sharpe']:.4f}",pct(a['cvar95']),pct(-a['maximum_drawdown'])]
 for y in ['2024','2025','2026'] for k in labels for a in [report['accounts'][k]['annual'][y]]])
table('exposure_table',['方法','股票','国债','黄金','现金'],[[labels[k]]+[pct(x) for x in report['accounts'][k]['full']['average_categories']] for k in labels])
table('cost_table',['方法','累计收益','年化半双边换手','费用（元）','月胜率'],[
 [labels[k],pct(a['cumulative_return']),f"{a['annual_half_turnover']:.2f}倍",f"{a['fees']:,.2f}",pct(a['monthly_win_rate'])]
 for k in labels for a in [report['accounts'][k]['full']]])
table('breach_table',['方法','目标 / 142','成交后 / 142','日终 / 666'],[
 [labels[k],a['target_breaches'],a['execution_breaches'],a['full']['risk_breach_days']] for k,a in report['accounts'].items()])
train=[]
for y in [2024,2025,2026]:
    p=ROOT/f'artifacts/joint-ppo/q5-au-v1/policy-{y}/complete.json'
    d=json.loads(p.read_text());train.append([y,'2021-01-04',str(d['last_training_date']),str(d['first_signal']),20])
table('train_table',['模型年份','历史起点','末训练日期','首评价信号','训练轮数'],train)
(OUT/'figure_sources.json').write_text(json.dumps({'description':'Frozen ledgers and summary; no new strategy evaluation','source_sha256':fingerprints,'figures':[p.name for p in FIG.glob('*.png')]},ensure_ascii=False,indent=2),encoding='utf-8')
print('Generated',len(list(FIG.glob('*.png'))),'figures and 6 tables')
