"""Add the frozen A500 comparison and refine six empirical report figures."""
from pathlib import Path
import json,shutil,re,difflib
import numpy as np
import pandas as pd
from report_joint_bond_selection import verify_files,digest,read
import update_report_v14_tenbp as old

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'docs/reports/multiasset-risk-v14-tenbp-benchmark'
DST=ROOT/'docs/reports/multiasset-risk-v14-a500'
OUT=ROOT/'artifacts/report-v14-a500'
RUN=ROOT/'artifacts/joint-ppo/a500-five-methods-v1'
LABELS={'a500':'A500指数','equal25':'四类等权','full_q5':'满仓股票','hmm_cvar':'HMM-CVaR','ppo_cvar':'PPO-CVaR'}
COLORS=['#383D44','#8973AB','#B56A42','#436E9F','#16857B']
STYLES=['--',':','-','-.','-']
P=old.P
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def edit(name,a,b):
    p=DST/name;s=p.read_text(encoding='utf-8');assert s.count(a)==1,(name,a[:80],s.count(a))
    p.write_text(s.replace(a,b),encoding='utf-8')

def prepare():
    n=verify_files(RUN)
    DST.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    for p in SRC.glob('*.tex'):shutil.copy2(p,DST/p.name)
    shutil.copytree(SRC/'figures',DST/'figures')
    for suffix in ['.pdf','.manifest.json','_LaTeX源文件.zip']:
        p=ROOT/'artifacts/deliverables'/('多资产配置风险管理研究报告_v1.4'+suffix)
        shutil.copy2(p,OUT/p.name)
    save(OUT/'sources.json',dict(run=RUN.relative_to(ROOT).as_posix(),manifest_sha256=digest(RUN/'complete.json'),
        verified_files=n,previous_report_sha256=digest(OUT/'多资产配置风险管理研究报告_v1.4.pdf'),
        index_cost=0,other_cost_per_side=.001,new_training=False,new_backtest=False,
        skills=['scientific-visualization','matplotlib'],figure_scope='six empirical figures; diagrams preserved'))

def text_and_tables(c):
    old.DST=DST
    extra='\n'.join('\\newcommand{\\Index'+n+'}{'+fmt(c['a500']['full'][f])+'}' for n,f,fmt in [
        ('Cumulative','cumulative_return',P),('Annual','annual_return',P),('Sharpe','sharpe',old.F),
        ('Cvar','cvar95',lambda x:P(x,4)),('Drawdown','maximum_drawdown',P)])
    with (DST/'metrics.tex').open('a',encoding='utf-8') as f:f.write(extra+'\n')
    rows=[]
    for label,field,fmt in [('累计收益','cumulative_return',P),('年化收益','annual_return',P),('年化波动','volatility',P),
       ('夏普比率','sharpe',old.F),(old.CV,'cvar95',lambda x:P(x,4)),('最大回撤幅度','maximum_drawdown',P),
       ('Calmar比率','calmar',old.F),('月胜率','monthly_win_rate',P),('年化半双边换手','annual_half_turnover',lambda x:f'{x:.2f}倍')]:
        rows.append([label]+[('—' if k=='a500' and field=='annual_half_turnover' else fmt(c[k]['full'][field])) for k in LABELS])
    old.table('table-full.tex','A500与四组策略的全期收益和风险','tab:full',['指标',*LABELS.values()],rows,
        '评价区间为2024年1月至2026年9月，共666日。A500为不扣费的价格指数，其余四组已扣除每边10 bp费用。CVaR和回撤以正的损失幅度表示。')
    p=DST/'table-full.tex';s=p.read_text(encoding='utf-8').replace(r'\centering\small',r'\centering\footnotesize\setlength{\tabcolsep}{4pt}');p.write_text(s,encoding='utf-8')
    rows=[]
    for label,field in [('年化波动下降','volatility'),(old.CV+'下降','cvar95'),('最大回撤幅度下降','maximum_drawdown')]:
        rows.append([label]+[P(1-c['ppo_cvar']['full'][field]/c[k]['full'][field]) for k in ['a500','equal25','full_q5','hmm_cvar']])
    rows.append(['夏普比率提高']+[old.F(c['ppo_cvar']['full']['sharpe']-c[k]['full']['sharpe']) for k in ['a500','equal25','full_q5','hmm_cvar']])
    old.table('table-reduction.tex','PPO-CVaR相对其他比较对象的变化','tab:reduction',
        ['指标','相对A500','相对等权','相对满仓股票','相对HMM'],rows,'风险下降幅度为负值，表示PPO该项风险更高。比较对象的选标的与资产比例不同。')
    rows=[]
    for year in ['2024','2025','2026']:
        for k,label in LABELS.items():
            v=c[k]['annual'][year];rows.append([year+('*' if year=='2026' else ''),label,P(v['cumulative_return']),old.F(v['sharpe']),P(v['cvar95'],4),P(v['maximum_drawdown'])])
    old.table('table-annual.tex','五组结果的分年收益与风险','tab:annual',['期间','方法','累计收益','夏普比率',old.CV,'回撤幅度'],rows,
        '2026*截至9月。A500不扣费，其余四组每边10 bp。分年回撤按该段净值峰值计算，组合实际跨年延续。')
    edit('main.tex','并加入A500指数、全部合格国债等权、黄金和现金各占25\\%的基准。',
         '并加入A500价格指数，以及股票、全部合格国债等权、黄金和现金各占25\\%的固定配置基准。')
    edit('main.tex','所有方案均扣除每边10 bp费用，PPO也在这一费率下重新训练。',
         '四组配置方案均扣除每边10 bp费用，PPO也在这一费率下重新训练；A500作为不扣费的市场参照。')
    edit('main.tex','PPO-CVaR的夏普比率最高，相比满仓股票和HMM-CVaR，其较差交易日的平均损失更小；',
         'A500年化收益为\\IndexAnnual，夏普为\\IndexSharpe。PPO-CVaR的夏普比率最高，相比A500、满仓股票和HMM-CVaR，其较差交易日的平均损失更小；')
    edit('background.tex','本文比较三种模型方案与四类等权基准的收益、夏普比率和尾部风险，',
         '本文以A500为市场参照，比较三种模型方案与四类等权基准的收益、夏普比率和尾部风险，')
    edit('experiment.tex','等权基准的股票部分使用中证A500价格指数，',
         '中证A500价格指数既作为独立市场基准，也作为等权基准的股票部分；')
    edit('experiment.tex','\\subsection{三种模型与等权基准的比较设置}',
         '\\subsection{三种模型、等权配置与A500的比较设置}')
    edit('experiment.tex','所有方案采用相同评价日期、信息截止和每边10 bp费用，持仓跨年延续。',
         '四组配置方案采用相同评价日期、信息截止和每边10 bp费用，持仓跨年延续；A500作为同区间的市场参照，不扣交易费用。')
    edit('experiment.tex','A500按指数点位模拟持有，费用按模拟份额的买卖金额计算。它是价格指数，不另计股票分红，也没有模拟ETF跟踪误差。发布前的指数历史属于回溯数据，本次只用于被动基准比较，不重新进入选股或PPO训练。',
         '独立A500基准以2023年12月29日收盘为起点，包含2024年1月2日的指数涨跌。它使用价格指数，不另计股票分红或ETF跟踪误差；发布前的历史属于回溯数据，仅用于基准比较。四类等权中的A500部分仍按实际买卖扣除10 bp费用。另以首个评价日收盘买入、扣10 bp后持有作为补充比较，累计收益为33.11\\%，夏普为0.6310；主表指数对应31.64\\%和0.6102。两者差异同时包含买入时点和费用，不能只解释为手续费影响。')
    edit('results.tex','表\\ref{tab:full}列出四种方案扣费后的表现。',
         '表\\ref{tab:full}列出A500指数与四组扣费后策略的表现。')
    edit('results.tex','年化收益的排序相同，说明在这段历史中，更多持有优选股票获得了较高收益。',
         'A500累计收益为\\IndexCumulative、年化收益为\\IndexAnnual。等权基准的累计收益仅比A500高0.40个百分点，但波动明显更小。三种模型的收益均高于A500，其中满仓股票收益最高。')
    edit('results.tex','在四种方案中最高；','在五组结果中最高；')
    edit('results.tex','三种模型与四类等权基准的累计净值和回撤','A500与四组策略的累计净值和回撤')
    edit('results.tex','四条曲线说明，最终赚得更多与持有过程中亏得更少，是两个不同的问题。',
         'A500的夏普为\\IndexSharpe，最大回撤为\\IndexDrawdown。PPO相对A500提高了收益，同时减少了波动与回撤；四类等权则以较小波动取得了接近A500的累计收益。')
    edit('results.tex','表\\ref{tab:reduction}将PPO与其他方案逐一比较。',
         '表\\ref{tab:reduction}将PPO与其他比较对象逐一比较。PPO的实现日CVaR相对A500降低51.98\\%，年化波动降低54.83\\%。')
    edit('results.tex','2024年，HMM累计收益22.41\\%，','2024年，A500累计收益12.98\\%，HMM累计收益22.41\\%，')
    edit('results.tex','2025年四种方案的收益均明显提高。','2025年五组收益均明显提高，A500累计收益22.43\\%。')
    edit('results.tex','等权基准为$-1.64\\%$。','等权基准为$-1.64\\%$，A500为$-4.83\\%$。')
    edit('results.tex','四种方案的收益左尾与全期收益波动比较','A500与四组策略的收益左尾和收益波动比较')
    edit('results.tex','右图中，PPO以略高于等权基准的波动取得了更高年化收益，但两者并非使用相同的股票和国债名单。',
         'A500的尾部损失大于等权、HMM和PPO，小于满仓股票。右图中，PPO以低于A500的波动取得更高年化收益；相比等权，它的收益和波动都略高。各方案使用的股票、国债名单与仓位不同。')
    edit('results.tex','各月的收益幅度见图\\ref{fig:monthly}。',
         'A500有18个月收益为正，月胜率54.55\\%。各月的收益幅度见图\\ref{fig:monthly}。')
    edit('results.tex','四种方案扣费后的月度收益分布','A500与四组策略的月度收益分布（A500不扣费）')
    edit('results.tex','表\\ref{tab:weights}与图\\ref{fig:weights}给出实际持仓。',
         '表\\ref{tab:weights}与图\\ref{fig:weights}给出四组配置方案的实际持仓。A500独立基准仅代表股票指数，未参与四类调仓。')
    edit('results.tex','等权基准不参加这里的预算比较，其实际尾部损失已列入前面的四方案表格。',
         'A500与等权基准不参加这里的预算比较，两者的实际尾部损失已列入前面的五组结果表。')
    edit('conclusion.tex','三种模型方案与四类等权基准在相同日期、每边10 bp费用下进行比较。',
         '三种模型方案与四类等权基准在相同日期、每边10 bp费用下进行比较，并加入不扣费的A500价格指数作为市场参照。')
    edit('conclusion.tex','加入简单等权基准后，结果更容易看清：',
         'A500年化收益为\\IndexAnnual，夏普为\\IndexSharpe。PPO年化收益高7.93个百分点，尾部损失和回撤也更小。加入简单等权基准后，结果更容易看清：')
    edit('conclusion.tex','四种方案使用的资产和股票比例不同。','四组配置方案使用的资产和股票比例不同，A500则代表单一股票指数。')
    edit('conclusion.tex','回测按每边 10 bp 扣除交易费用。','四组配置方案按每边 10 bp 扣除交易费用，A500指数参照不扣费。')
    (DST/'headers.tex').write_text(r'\newcommand{\reportheader}{\rightmark}'+'\n',encoding='utf-8')

def plot(c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as md
    from matplotlib.lines import Line2D
    from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
    from matplotlib.patches import Patch
    nav=pd.read_csv(RUN/'normalized-nav.csv');ret=pd.read_csv(RUN/'daily-returns.csv')
    t=pd.to_datetime(nav.date.astype(str));daily={}
    paths=read(ROOT/'configs/report-current-evidence.json')['account_paths']
    for k,path in paths.items():
        records=[]
        for line in (Path(path)/'ledger.jsonl').open(encoding='utf-8'):
            d=json.loads(line);records.append({f:d[f] for f in ['date','categories']+([] if k=='equal25' else ['current_cvar','budget','excess'])})
        daily[k]=pd.DataFrame(records);assert daily[k].date.tolist()==ret.date.tolist()
    ft=DST/'figures'
    def finish(fig,name):
        for ext in ['pdf','png','svg']:fig.savefig(ft/f'{name}.{ext}',dpi=320,facecolor='white')
        plt.close(fig)
    def clean(ax):
        ax.grid(axis='y',color='#E3E7EB',lw=.55);ax.set_axisbelow(True);ax.margins(x=.015)
        ax.tick_params(length=2.8,width=.6,color='#91A0AB')
    def dateaxis(ax):
        ax.xaxis.set_major_locator(md.MonthLocator(bymonth=[1,7]));ax.xaxis.set_major_formatter(md.DateFormatter('%Y-%m'))
    def legend(fig):
        fig.legend([Line2D([0],[0],c=c,ls=ls,lw=1.6) for c,ls in zip(COLORS,STYLES)],LABELS.values(),
            loc='outside upper center',ncol=5,frameon=False,handlelength=2.4,columnspacing=1.1,fontsize=8.5)
    style={'font.family':['Microsoft YaHei'],'font.size':9,'axes.titlesize':10,'axes.labelsize':9,
           'xtick.labelsize':8,'ytick.labelsize':8,'text.color':'#303740','axes.labelcolor':'#303740',
           'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ADB7C0','axes.linewidth':.6,
           'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none'}
    with plt.rc_context(style):
        fig,axs=plt.subplots(2,1,sharex=True,figsize=(7.2,4.65),layout='constrained',gridspec_kw={'height_ratios':[1.65,1]});legend(fig)
        for k,col,ls in zip(LABELS,COLORS,STYLES):
            v=nav[k].to_numpy();axs[0].plot(t,v,c=col,ls=ls,lw=1.35)
            axs[1].plot(t,(v/np.maximum.accumulate(v)-1)*100,c=col,ls=ls,lw=1.0)
        axs[0].set_ylabel('累计净值（起点 = 1）');axs[1].set_ylabel('回撤 / %')
        axs[0].text(.01,.96,'(a) 累计表现',transform=axs[0].transAxes,va='top',fontsize=9)
        axs[1].text(.01,.08,'(b) 从前期高点的跌幅',transform=axs[1].transAxes,fontsize=8)
        for ax in axs:clean(ax)
        dateaxis(axs[1]);finish(fig,'nav_drawdown')

        fig,axs=plt.subplots(1,3,figsize=(7.2,3.15),layout='constrained');legend(fig)
        for ax,f,title,mul in zip(axs,['sharpe','cvar95','cumulative_return'],['(a) 夏普比率',r'(b) 日 CVaR$_{0.95}$ / %','(c) 累计收益 / %'],[1,100,100]):
            for i,(k,col) in enumerate(zip(LABELS,COLORS)):
                vals=[c[k]['annual'][str(y)][f]*mul for y in [2024,2025,2026]]
                ax.bar(np.arange(3)+(i-2)*.16,vals,width=.145,color=col,linewidth=0)
            ax.axhline(0,color='#8996A1',lw=.6);ax.set_xticks(range(3),['2024','2025','2026*'])
            ax.set_title(title,loc='left',fontsize=9);clean(ax)
        finish(fig,'annual')

        fig,axs=plt.subplots(1,2,figsize=(7.2,3.55),layout='constrained');legend(fig)
        offsets={'a500':(4,-16),'equal25':(0,-18),'full_q5':(0,10),'hmm_cvar':(0,11),'ppo_cvar':(-4,11)}
        for k,col,ls in zip(LABELS,COLORS,STYLES):
            r=np.sort(ret[k].to_numpy())*100;q=(np.arange(len(r))+.5)/len(r)*100
            axs[0].plot(q,r,c=col,ls=ls,lw=1.25)
            v=c[k]['full'];x=v['volatility']*100;y=v['annual_return']*100
            axs[1].scatter(x,y,c=col,s=40,edgecolors='white',linewidth=.6,zorder=3)
            axs[1].annotate(LABELS[k],(x,y),xytext=offsets[k],textcoords='offset points',ha='center',fontsize=8,color=col)
        axs[0].set(xlim=(0,10),ylim=(-12.5,.4),xlabel='从最差收益起的样本占比 / %',ylabel='净日收益 / %')
        axs[0].axvline(5,c='#AAB3BA',ls=':',lw=.8);axs[0].set_title('(a) 较差交易日的收益',loc='left',fontsize=9)
        axs[1].set(xlim=(4,37),ylim=(5,36),xlabel='年化波动 / %',ylabel='年化收益 / %');axs[1].set_title('(b) 收益与波动',loc='left',fontsize=9)
        for ax in axs:clean(ax)
        finish(fig,'tail_risk_return')

        fig,axs=plt.subplots(3,1,figsize=(7.2,5.2),layout='constrained')
        values=[v*100 for a in c.values() for v in a['monthly_returns'].values()];lim=max(abs(min(values)),abs(max(values)))
        cmap=LinearSegmentedColormap.from_list('return',['#A95E4D','#FBFBF9','#237E76']);cmap.set_bad('#EDF0F2');norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
        for ax,year in zip(axs,['2024','2025','2026']):
            values=np.array([[c[k]['monthly_returns'].get(f'{year}{m:02}',np.nan)*100 for m in range(1,13)] for k in LABELS])
            im=ax.imshow(values,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
            ax.set_xticks(range(12),[str(m) for m in range(1,13)]);ax.set_yticks(range(5),LABELS.values());ax.tick_params(length=0,pad=4)
            ax.set_xticks(np.arange(-.5,12,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True)
            ax.grid(which='minor',c='white',lw=1);ax.tick_params(which='minor',bottom=False,left=False)
            for spine in ax.spines.values():spine.set_visible(False)
            ax.set_title(year+('（1—9月）' if year=='2026' else ''),loc='left',fontsize=9)
            for i in range(5):
                for j in range(12):
                    v=values[i,j];text='—' if not np.isfinite(v) else f'{0 if abs(v)<.05 else v:.1f}'
                    ax.text(j,i,text,ha='center',va='center',fontsize=7.2,c='white' if np.isfinite(v) and abs(v)>.66*lim else '#303740')
        axs[-1].set_xlabel('月份');fig.colorbar(im,ax=axs,shrink=.85,aspect=35,pad=.02,label='月收益 / %')
        finish(fig,'monthly')

        assets=['#51769D','#76A99B','#D3B361','#E3E7EA']
        fig,axs=plt.subplots(4,1,sharex=True,sharey=True,figsize=(7.2,5.7),layout='constrained')
        fig.legend([Patch(fc=col) for col in assets],['股票','国债','黄金','现金'],loc='outside upper center',ncol=4,frameon=False,fontsize=9)
        for ax,(k,d) in zip(axs,daily.items()):
            v=np.array(d.categories.tolist()).T*100;ax.stackplot(t[1:],v,colors=assets,linewidth=0)
            ax.set(ylim=(0,100),yticks=[0,50,100],ylabel='权重 / %');ax.margins(x=0)
            ax.set_title(LABELS[k],loc='left',fontsize=9)
            ax.text(1,1.04,f'平均股票 {v[0].mean():.2f}%',transform=ax.transAxes,ha='right',fontsize=8,c='#5C6975')
            ax.tick_params(length=2,width=.5)
        dateaxis(axs[-1]);finish(fig,'weights')

        fig,axs=plt.subplots(3,1,sharex=True,sharey=True,figsize=(7.2,4.5),layout='constrained')
        fig.legend([Line2D([0],[0],c='#637382'),Line2D([0],[0],c='#3D4249',ls='--'),Patch(fc='#D69A86',alpha=.35)],
                   ['实线：持仓风险','虚线：风险预算','高于预算部分'],loc='outside upper center',ncol=3,frameon=False,fontsize=8.5)
        ymax=max(max(daily[k].current_cvar.max(),daily[k].budget.max()) for k in ['full_q5','hmm_cvar','ppo_cvar'])*105
        for ax,k,col in zip(axs,['full_q5','hmm_cvar','ppo_cvar'],COLORS[2:]):
            d=daily[k];risk=d.current_cvar.to_numpy()*100;budget=d.budget.to_numpy()*100
            ax.plot(t[1:],risk,c=col,lw=1.0);ax.plot(t[1:],budget,c='#3D4249',ls='--',lw=.85)
            ax.fill_between(t[1:],risk,budget,where=d.excess.to_numpy()>2e-6,color='#D69A86',alpha=.35)
            ax.set(ylim=(0,ymax),ylabel='情景损失 / %');ax.set_title(LABELS[k],loc='left',fontsize=9)
            ax.text(1,1.04,f'高于预算 {int((d.excess>2e-6).sum())} / 666 日',transform=ax.transAxes,ha='right',fontsize=8,c='#5C6975');clean(ax)
        dateaxis(axs[-1]);finish(fig,'daily_cvar')
    save(OUT/'figure-provenance.json',dict(sources=[str(RUN/'comparison.json'),str(RUN/'normalized-nav.csv'),str(RUN/'daily-returns.csv')],
        preserved='network.pdf and both TikZ diagrams',six_figures=True,colors=dict(zip(LABELS,COLORS)),
        smoothing=False,missing_months='gray dash; 2026 Oct-Dec unavailable',risk_scope='three model accounts only',
        method='same scales; original daily values; vector PDF and SVG; 320dpi PNG',matplotlib=matplotlib.__version__))

def audit_source():
    pattern=re.compile(r'\\begin\{equation\}.*?\\end\{equation\}',re.S);n=0;diff=[]
    for p in SRC.glob('*.tex'):
        a=p.read_text(encoding='utf-8');b=(DST/p.name).read_text(encoding='utf-8')
        assert pattern.findall(a)==pattern.findall(b),p.name;n+=len(pattern.findall(b))
        diff.extend(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='before/'+p.name,tofile='after/'+p.name))
    assert n==30
    for name in ['methods.tex','theory.tex','references.tex','table-weights.tex','table-risk.tex']:
        assert (SRC/name).read_bytes()==(DST/name).read_bytes(),name
    assert digest(SRC/'figures/network.pdf')==digest(DST/'figures/network.pdf')
    (OUT/'source-changes.diff').write_text(''.join(diff),encoding='utf-8')
    save(DST/'sources.json',read(OUT/'sources.json'))

if __name__=='__main__':
    prepare();comp=read(RUN/'comparison.json');text_and_tables(comp);plot(comp);audit_source()
    print('A500 report prepared; 30 equations and diagrams unchanged.')
