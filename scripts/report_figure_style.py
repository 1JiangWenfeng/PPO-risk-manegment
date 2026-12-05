"""Publication figures for the frozen course report; visual transformations only."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

LABELS = {'full_q5':'满仓股票基准', 'hmm_cvar':'HMM-CVaR', 'ppo_cvar':'PPO-CVaR'}
COLORS = ['#B66B45', '#416B9C', '#16837A']
INK, MUTED, GRID = '#243748', '#60717F', '#E5EBEF'
ASSET_COLORS = ['#446D98', '#6AA99B', '#D5AF59', '#DDE3E9']
LINESTYLES = ['-', '--', '-']


def render(data, report, destination, *, hidden_widths=(64, 64)):
    plt.rcParams.update({
        'font.family':'Microsoft YaHei', 'font.size':10.5,
        'axes.labelsize':10, 'axes.titlesize':11, 'axes.titleweight':'medium',
        'axes.titlelocation':'left', 'axes.titlepad':10,
        'text.color':INK, 'axes.labelcolor':MUTED, 'xtick.color':MUTED, 'ytick.color':MUTED,
        'axes.edgecolor':'#CCD5DD', 'axes.linewidth':.65,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.unicode_minus':False, 'grid.color':GRID, 'grid.linewidth':.65,
        'xtick.labelsize':9, 'ytick.labelsize':9,
        'xtick.major.size':0, 'ytick.major.size':0,
        'legend.frameon':False, 'legend.fontsize':9.5,
        'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.dpi':260,
    })

    def save(fig, name):
        for extension in ('pdf', 'png'):
            fig.savefig(destination/f'{name}.{extension}', facecolor='white', bbox_inches='tight', pad_inches=.12)
        plt.close(fig)

    def clean(ax, axis='y'):
        ax.set_axisbelow(True)
        ax.grid(axis=axis)
        ax.tick_params(pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))

    def dates(ax, last=True):
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        if not last: ax.tick_params(axis='x', labelbottom=False)

    def strategy_legend(fig, y=1.01):
        handles=[Line2D([0],[0],color=c,lw=2,ls=ls) for c,ls in zip(COLORS,LINESTYLES)]
        fig.legend(handles, list(LABELS.values()), loc='upper center', bbox_to_anchor=(.53,y),
                   ncol=3, handlelength=2.6, columnspacing=2.)

    def card(ax, x,y,w,h,title,body='',fc='#F1F5F8',accent='#416B9C',fs=11):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',
                                    fc=fc,ec='#D4DEE5',lw=.8))
        ax.plot([x+.015,x+w-.015],[y+h-.016]*2,c=accent,lw=2,solid_capstyle='round')
        ax.text(x+w/2,y+h*(.64 if body else .47),title,ha='center',va='center',fontsize=fs,fontweight='medium')
        if body:ax.text(x+w/2,y+h*.27,body,ha='center',va='center',fontsize=9.2,color=MUTED,linespacing=1.5)

    def arrow(ax,a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',mutation_scale=10,lw=1,color='#8196A7',shrinkA=2,shrinkB=2))

    fig,ax=plt.subplots(figsize=(7.6,5.2));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    for x,title,body,c in zip([.015,.355,.695],['股票候选','国债候选','黄金与现金'],
                            ['滚动前向因子得分\n优选前20% · 五桶结构','LambdaRank因子得分\n优选前20% · 类内等权','Au99.99单资产\n现金独立结转'],ASSET_COLORS):
        card(ax,x,.79,.29,.18,title,body,accent=c)
        arrow(ax,(x+.145,.78),(x+.145,.69))
    card(ax,.015,.49,.97,.20,'PPO：形成四类配置偏好','输入：市场统计、候选篮子、HMM与实际账户状态',fc='#EDF6F3',accent=COLORS[2],fs=12)
    card(ax,.015,.23,.435,.20,'步骤一：类别权重','CVaR预算、换手与集中度约束',fc='#FBF6EA',accent='#C09A48',fs=11)
    card(ax,.55,.23,.435,.20,'步骤二：股票桶权重','锁定类别总额，再调整股票桶',fc='#FBF6EA',accent='#C09A48',fs=11)
    arrow(ax,(.46,.33),(.54,.33))
    # First stage is the entry to the risk block; link both stages through one directed path.
    ax.plot([.5,.5,.235],[.48,.455,.455],c='#8196A7',lw=1)
    arrow(ax,(.235,.455),(.235,.435))
    arrow(ax,(.765,.22),(.765,.17))
    card(ax,.015,.015,.97,.15,'执行、记账与风险反馈','实际成交 → 数量与现金 → 日终净值、回撤及风险复核',accent='#7B8E9E')
    save(fig,'architecture')

    fig,ax=plt.subplots(figsize=(7.6,2.35));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    for i,(x,title,body) in enumerate(zip([.012,.267,.522,.777],
            ['t−1 · 信息截止','t · 周度信号','t+1 · 执行','持有期 · 结转'],
            ['历史行情、风险场景\n及账户估值','配置偏好、风险约束\n与冻结订单','下一共同交易日\n模拟成交并扣费','逐日估值与现金流\n成交后、日终复核'])):
        card(ax,x,.27,.21,.57,title,body,fs=10.2,accent=COLORS[2] if i==2 else COLORS[1])
        if i<3:arrow(ax,(x+.218,.55),(x+.247,.55))
    ax.text(.5,.08,'数量按 t−1 估值冻结；成交价变化与未成交会使实际持仓偏离目标。',ha='center',fontsize=9.2,color=MUTED)
    save(fig,'timeline')

    fig,ax=plt.subplots(figsize=(7.6,4.8));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    card(ax,.025,.72,.22,.20,'62维状态','训练段标准化',fs=10.5)
    first, second = hidden_widths
    card(ax,.37,.72,.28,.20,f'Actor：{first} → {second} → 3','Tanh · 原始高斯动作',fc='#EDF6F3',accent=COLORS[2],fs=10)
    card(ax,.75,.72,.22,.20,'四类偏好','Softmax；现金logit=0',fc='#FBF6EA',accent='#C09A48',fs=10)
    card(ax,.025,.40,.28,.20,f'Critic：{first} → {second} → 1','Tanh · 状态价值',fs=10)
    card(ax,.37,.40,.28,.20,'奖励与下一状态','净收益 · 回撤 · 实际持仓',fc='#EDF6F3',accent=COLORS[2],fs=10)
    card(ax,.75,.40,.22,.20,'风险约束与执行','CVaR → 订单 → 账户',fc='#FBF6EA',accent='#C09A48',fs=10)
    card(ax,.37,.075,.28,.20,'PPO更新','优势估计 · 裁剪目标',fs=10.5)
    for a,b in [((.255,.82),(.36,.82)),((.66,.82),(.74,.82)),((.135,.71),(.135,.61)),
                ((.86,.71),(.86,.61)),((.74,.50),(.66,.50)),((.51,.39),(.51,.285))]:arrow(ax,a,b)
    ax.plot([.165,.165,.36],[.39,.175,.175],c='#8196A7',lw=1)
    arrow(ax,(.30,.175),(.36,.175))
    # Next state enters the next decision; gradient updates apply only to networks.
    ax.plot([.51,.51,.285,.285,.245],[.61,.65,.65,.68,.68],c='#8196A7',lw=1)
    arrow(ax,(.245,.68),(.20,.71))
    ax.text(.43,.665,'下一决策',fontsize=8,color=MUTED,ha='center')
    ax.plot([.66,.70,.70,.51],[.175,.175,.975,.975],c='#8196A7',lw=1,ls='--')
    arrow(ax,(.51,.975),(.51,.93))
    ax.plot([.36,.09,.09],[.13,.13,.34],c='#8196A7',lw=1,ls='--')
    arrow(ax,(.09,.34),(.09,.39))
    ax.text(.81,.22,'虚线：网络参数更新\n风险求解器独立运行',fontsize=8.5,color=MUTED,ha='center',va='center')
    save(fig,'network')

    fig,axs=plt.subplots(2,1,figsize=(7.6,5.0),sharex=True,gridspec_kw={'height_ratios':[1.1,1]})
    fig.subplots_adjust(left=.105,right=.94,bottom=.08,top=.87,hspace=.27)
    strategy_legend(fig,.99)
    for (k,d),c,ls in zip(data.items(),COLORS,LINESTYLES):
        nav=d.nav.to_numpy()/1e6;dd=nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1
        axs[0].plot(d.time,nav,c=c,ls=ls,lw=1.35)
        axs[1].plot(d.time,dd*100,c=c,ls=ls,lw=1.05)
        axs[0].scatter(d.time.iloc[-1],nav[-1],c=c,s=16,zorder=3)
        axs[0].annotate(f'{nav[-1]:.2f}',(d.time.iloc[-1],nav[-1]),xytext=(7,0),textcoords='offset points',color=c,va='center',fontsize=9)
    axs[0].set_title('(a) 累计净值',loc='left');axs[0].set_ylabel('初始净值 = 1')
    axs[1].set_title('(b) 历史峰值回撤',loc='left');axs[1].set_ylabel('回撤 / %')
    axs[1].axhline(0,c='#AAB7C2',lw=.6)
    for i,ax in enumerate(axs):clean(ax);dates(ax,last=i==1)
    axs[0].set_xlim(data['ppo_cvar'].time.iloc[0],data['ppo_cvar'].time.iloc[-1]+pd.Timedelta(days=55))
    save(fig,'nav_drawdown')

    fig,axs=plt.subplots(3,1,figsize=(7.6,5.9),sharex=True)
    fig.subplots_adjust(left=.085,right=.985,bottom=.075,top=.90,hspace=.4)
    fig.legend([Patch(fc=c) for c in ASSET_COLORS],['股票','国债','黄金','现金'],
               loc='upper center',bbox_to_anchor=(.55,1.0),ncol=4,handlelength=1.4,columnspacing=2.2)
    for i,(ax,(k,d)) in enumerate(zip(axs,data.items())):
        cats=np.array(d.categories.tolist()).T*100
        ax.stackplot(d.time,cats,colors=ASSET_COLORS,linewidth=0)
        ax.set_ylim(0,100);ax.set_yticks([0,50,100]);ax.set_ylabel('权重 / %')
        ax.set_title(f'({chr(97+i)}) {LABELS[k]}',loc='left')
        ax.text(1,1.12,f'平均股票 {cats[0].mean():.2f}%',ha='right',transform=ax.transAxes,color=MUTED,fontsize=9)
        ax.set_xlim(d.time.iloc[0],d.time.iloc[-1]);dates(ax,last=i==2)
    save(fig,'weights')

    fig,axs=plt.subplots(1,3,figsize=(7.6,3.15))
    fig.subplots_adjust(left=.055,right=.99,bottom=.12,top=.76,wspace=.38)
    fig.legend([Patch(fc=c) for c in COLORS],list(LABELS.values()),loc='upper center',bbox_to_anchor=(.52,.99),ncol=3,columnspacing=1.6,handlelength=1.3)
    for a,field,title,scale in zip(axs,['sharpe','cvar95','cumulative_return'],
                                  ['(a) 夏普比率','(b) 日CVaR95 / %','(c) 累计收益 / %'],[1,100,100]):
        x=np.arange(3)
        for j,(k,c) in enumerate(zip(LABELS,COLORS)):
            vals=[report['accounts'][k]['annual'][y][field]*scale for y in ['2024','2025','2026']]
            a.bar(x+(j-1)*.24,vals,width=.22,color=c,zorder=3)
        a.set_xticks(x,['2024','2025','2026*']);a.set_title(title,fontsize=10)
        clean(a);a.margins(y=.12)
    save(fig,'annual')

    fig,axs=plt.subplots(1,2,figsize=(7.6,3.6))
    fig.subplots_adjust(left=.09,right=.98,bottom=.16,top=.78,wspace=.32)
    strategy_legend(fig,1.0)
    axs[0].axvspan(0,5,color='#F0F3F6',zorder=0)
    for (k,d),c,ls in zip(data.items(),COLORS,LINESTYLES):
        returns=np.sort(d.return_net.to_numpy())*100
        probability=(np.arange(len(returns))+.5)/len(returns)*100
        axs[0].plot(probability,returns,c=c,ls=ls,lw=1.4)
        a=report['accounts'][k]['full'];x,y=a['volatility']*100,a['annual_return']*100
        axs[1].scatter(x,y,color=c,s=70,zorder=3,edgecolors='white',linewidth=.9)
        axs[1].annotate(LABELS[k],(x,y),xytext=(-4,10),textcoords='offset points',ha='center',fontsize=8.6,color=c)
    axs[0].axvline(5,color='#A7B5C1',ls='--',lw=.8)
    axs[0].set(xlim=(0,10),xlabel='经验分位数 / %',ylabel='净日收益 / %');axs[0].set_title('(a) 收益分布左尾')
    axs[1].set(xlim=(0,38),ylim=(0,40),xlabel='年化波动率 / %',ylabel='年化收益 / %');axs[1].set_title('(b) 收益与波动')
    for ax in axs:clean(ax,axis='both')
    save(fig,'tail_risk_return')

    fig,axs=plt.subplots(2,1,figsize=(7.6,5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.98,bottom=.085,top=.94,hspace=.36)
    ymax=max(max(data[k].budget.max(),data[k].current_cvar.max()) for k in ('hmm_cvar','ppo_cvar'))*100*1.12
    for i,(ax,k) in enumerate(zip(axs,['hmm_cvar','ppo_cvar'])):
        d=data[k];c=COLORS[list(LABELS).index(k)]
        budget=d.budget.to_numpy()*100;risk=d.current_cvar.to_numpy()*100
        ax.plot(d.time,budget,c='#303943',ls='--',lw=1.25,label='共同动态预算')
        ax.plot(d.time,risk,c=c,lw=1.15,label='日终情景CVaR')
        ax.fill_between(d.time,risk,budget,where=risk>budget+2e-4,interpolate=True,color='#D57C72',alpha=.25,label='超过预算区间')
        ax.set_title(f'({chr(97+i)}) {LABELS[k]}');ax.set_ylabel('情景损失 / %');ax.set_ylim(0,ymax)
        ax.legend(ncol=3,fontsize=8,loc='upper right',handlelength=1.5,columnspacing=.9)
        clean(ax);dates(ax,last=i==1)
        ax.set_xlim(d.time.iloc[0],d.time.iloc[-1])
    save(fig,'risk_budget')

    # Calendar layout: shared diverging scale, missing future months left blank.
    fig,axs=plt.subplots(3,1,figsize=(7.6,4.8))
    fig.subplots_adjust(left=.165,right=.88,bottom=.09,top=.93,hspace=.6)
    allvalues=[v*100 for vals in report['monthly_returns'].values() for v in vals.values()]
    limit=max(abs(min(allvalues)),abs(max(allvalues)))
    cmap=LinearSegmentedColormap.from_list('report_returns',['#B25F50','#FAFBFC','#267E78'])
    cmap.set_bad('#F0F2F4');norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    for i,(ax,year) in enumerate(zip(axs,['2024','2025','2026'])):
        a=np.full((3,12),np.nan)
        for row,k in enumerate(LABELS):
            for m in range(1,13):
                key=f'{year}{m:02d}'
                if key in report['monthly_returns'][k]:a[row,m-1]=report['monthly_returns'][k][key]*100
        im=ax.imshow(a,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
        ax.set_title(year+('（截至9月）' if year=='2026' else ''),fontsize=10,pad=7)
        ax.set_yticks(range(3),LABELS.values());ax.set_xticks(range(12),[f'{m}月' for m in range(1,13)])
        ax.tick_params(axis='both',labelsize=8,pad=5)
        for r in range(3):
            for m in range(12):
                v=a[r,m]
                label = ('0.0' if abs(v) < .05 else f'{v:.1f}') if np.isfinite(v) else '—'
                ax.text(m,r,label,ha='center',va='center',fontsize=7.6,
                        color='white' if np.isfinite(v) and abs(v)>.60*limit else INK)
        ax.set_xticks(np.arange(-.5,12,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
        ax.grid(which='minor',color='white',lw=1.2);ax.tick_params(which='minor',length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    cb=fig.colorbar(im,cax=fig.add_axes([.91,.18,.016,.61]));cb.set_label('月收益 / %',labelpad=7);cb.outline.set_visible(False)
    save(fig,'monthly')
