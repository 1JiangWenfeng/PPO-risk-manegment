"""Synchronize only affected report sections with audited 28-factor / 10bp results."""
from pathlib import Path
import sys,json,shutil,hashlib,re,difflib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from report_joint_bond_selection import verify_files,performance
SRC=ROOT/'docs/reports/multiasset-risk-v14-word-revision'
DST=ROOT/'docs/reports/multiasset-risk-v14-tenbp-benchmark'
OUT=ROOT/'artifacts/report-v14-tenbp-benchmark'
BENCH=ROOT/'artifacts/joint-ppo/equal25-a500-all-bonds-v1'
RUN=ROOT/'artifacts/joint-ppo/ten-bp-v4'
PATHS={'equal25':BENCH,'full_q5':RUN/'full_q5_10bp/capital_100m/full_q5',
       'hmm_cvar':RUN/'hmm_10bp/capital_100m/hmm_cvar',
       'ppo_cvar':RUN/'retrained_ppo_10bp/capital_100m/ppo_cvar'}
NAMES={'equal25':'四类等权基准','full_q5':'满仓股票','hmm_cvar':'HMM-CVaR','ppo_cvar':'PPO-CVaR'}
PRE={'equal25':'Base','full_q5':'Full','hmm_cvar':'Hmm','ppo_cvar':'Ppo'}
P=lambda v,n=2:f'{v*100:.{n}f}'+r'\%'
F=lambda v:f'{v:.4f}'
CV=r'实现日CVaR$_{0.95}$'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def put(name,s):(DST/name).write_text(s,encoding='utf-8')
def edit(name,old,new):
    p=DST/name;s=p.read_text(encoding='utf-8');assert s.count(old)==1,(name,old[:70],s.count(old))
    p.write_text(s.replace(old,new),encoding='utf-8')


def table(name,caption,label,header,rows,note=''):
    t=r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+caption+r'}\label{'+label+'}\n'
    t+=r'\begin{tabular}{l'+('r'*(len(header)-1))+r'}\toprule'+'\n'
    t+=' & '.join(header)+r'\\\midrule'+'\n'
    t+='\n'.join(' & '.join(row)+r'\\' for row in rows)+'\n'+r'\bottomrule\end{tabular}'+'\n'
    if note:t+=r'\note{'+note+'}\n'
    put(name,t+r'\end{table}'+'\n')


def prepare():
    verified={str(p):verify_files(p) for p in (BENCH,RUN)}
    source_sha={str(p/'complete.json'):sha(p/'complete.json') for p in (BENCH,RUN)}
    DST.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    for p in SRC.glob('*.tex'):shutil.copy2(p,DST/p.name)
    shutil.copytree(SRC/'figures',DST/'figures')
    for suffix in ('.pdf','.manifest.json','_LaTeX源文件.zip'):
        p=ROOT/'artifacts/deliverables'/('多资产配置风险管理研究报告_v1.4'+suffix)
        shutil.copy2(p,OUT/(p.stem+'_更新前'+p.suffix))
    reports=read(BENCH/'comparison.json');data={};steps={}
    for key,path in PATHS.items():
        rows=[]
        for line in (path/'ledger.jsonl').open(encoding='utf-8'):
            d=json.loads(line);rows.append({k:d[k] for k in ['date','nav','return_net','categories','fee','cash']+
                ([] if key=='equal25' else ['current_cvar','budget','excess'])})
        data[key]=pd.DataFrame(rows);data[key]['time']=pd.to_datetime(data[key]['date'].astype(str))
        assert len(rows)==666 and [r['date'] for r in rows]==data['equal25']['date'].tolist()
        np.testing.assert_allclose(np.cumprod(data[key].return_net+1)*1e8,data[key].nav,rtol=1e-10)
        audit=[dict(r,excess=r.get('excess',0),gross_turnover=0,requests=0,unfilled=0) for r in rows]
        recalculated=performance(audit)
        for metric in ('cumulative_return','annual_return','volatility','sharpe','cvar95','maximum_drawdown'):
            np.testing.assert_allclose(recalculated[metric],reports[key]['full'][metric],rtol=1e-10,atol=1e-10)
        if key!='equal25':
            steps[key]=[json.loads(s) for s in (path/'decisions.jsonl').open(encoding='utf-8')]
            assert len(steps[key])==142
    save(OUT/'report-evidence.json',dict(accounts=reports,account_paths={k:str(v) for k,v in PATHS.items()},
        source_sha256=source_sha,verified_files=verified,treasury_numeric_factors=28,explicit_missing_masks=False,
        cost_per_side=.001,ppo_training_cost_per_side=.001,common_dates=True,
        common_model_risk_budgets=True,benchmark_risk_budget_comparison=False,
        bond_transition='both HMM/PPO retain old bonds reduce only',new_training=False,new_backtest=False))
    return reports,data,steps


def tables(reports,data,steps):
    macros=[]
    fields=[('annual_return','Annual',P),('cumulative_return','Cumulative',P),('volatility','Volatility',P),
            ('cvar95','Cvar',lambda x:P(x,4)),('maximum_drawdown','Drawdown',P),('sharpe','Sharpe',F),('calmar','Calmar',F)]
    for k,pre in PRE.items():
        for field,n,fmt in fields:macros.append('\\newcommand{\\'+pre+n+'}{'+fmt(reports[k]['full'][field])+'}')
        macros.append('\\newcommand{\\'+pre+'Stock}{'+P(reports[k]['full']['average_categories'][0])+'}')
        if k!='equal25':macros.append('\\newcommand{\\'+pre+'Scenario}{'+P(data[k].current_cvar.mean())+'}')
    for k in ['full_q5','hmm_cvar']:
        macros.append(r'\newcommand{\Ppo'+PRE[k]+'CvarReduction}{'+P(1-reports['ppo_cvar']['full']['cvar95']/reports[k]['full']['cvar95'])+'}')
    put('metrics.tex','\n'.join(macros)+'\n')
    rows=[]
    for label,field,fmt in [('累计收益','cumulative_return',P),('年化收益','annual_return',P),('年化波动','volatility',P),
        ('夏普比率','sharpe',F),(CV,'cvar95',lambda x:P(x,4)),('最大回撤幅度','maximum_drawdown',P),
        ('Calmar比率','calmar',F),('月胜率','monthly_win_rate',P),('年化半双边换手','annual_half_turnover',lambda x:f'{x:.2f}倍')]:
        rows.append([label]+[fmt(reports[k]['full'][field]) for k in NAMES])
    table('table-full.tex','2024年1月至2026年9月的全期收益与风险','tab:full',['指标',*NAMES.values()],rows,
          'CVaR和最大回撤均以正的损失幅度表示。收益已扣除每边10 bp费用，四种方案均覆盖666个交易日。')
    rows=[]
    for label,field in [('年化波动下降','volatility'),(CV+'下降','cvar95'),('最大回撤幅度下降','maximum_drawdown')]:
        rows.append([label]+[P(1-reports['ppo_cvar']['full'][field]/reports[k]['full'][field]) for k in ['equal25','full_q5','hmm_cvar']])
    rows.append(['夏普比率提高']+[F(reports['ppo_cvar']['full']['sharpe']-reports[k]['full']['sharpe']) for k in ['equal25','full_q5','hmm_cvar']])
    table('table-reduction.tex','PPO-CVaR相对其他方案的收益风险变化','tab:reduction',
          ['指标','相对等权基准','相对满仓股票','相对HMM-CVaR'],rows,
          '下降幅度为负值表示风险反而更高。比较对象同时包含选标的和配置规则的差异。')
    rows=[]
    for year in ('2024','2025','2026'):
        for k,label in NAMES.items():
            v=reports[k]['annual'][year]
            rows.append([year+('*' if year=='2026' else ''),label,P(v['cumulative_return']),F(v['sharpe']),P(v['cvar95'],4),P(v['maximum_drawdown'])])
    table('table-annual.tex','分年累计收益与风险表现','tab:annual',['期间','方法','累计收益','夏普比率',CV,'回撤幅度'],rows,
          '2026*为截至9月的不完整年度。分年回撤以该段净值峰值计算，实际组合跨年连续。')
    table('table-weights.tex','日终实际持仓的时间平均值','tab:weights',['方法','股票','国债','黄金','现金'],
          [[label,*[P(v) for v in reports[k]['full']['average_categories']]] for k,label in NAMES.items()],
          r'等权基准在周度调仓时设定各25\%目标；价格变化、费用和未成交会使实际比例偏离目标。')
    table('table-risk.tex','三种模型方案超过共同情景风险参照的次数','tab:risk',['方法','目标（142次）','交易后（142次）','日终（666日）'],
        [[NAMES[k],str(reports[k]['target_breaches']),str(reports[k]['execution_breaches']),str(reports[k]['full']['risk_breach_days'])]
         for k in ['full_q5','hmm_cvar','ppo_cvar']],
        '满仓股票不施加CVaR约束，其次数仅作参照。等权基准不参加本表的共同风险预算比较，尾部风险仍按实际日收益评价。')


def text(reports,data):
    main=(DST/'main.tex').read_text(encoding='utf-8');a=main.index('\\begin{abstract}\n')+len('\\begin{abstract}\n');b=main.index('\n\\par\\vspace',a)
    abstract=r'''本文研究如何在股票、国债、黄金与现金之间分配资产，并控制较大亏损。股票采用LightGBM、XGBoost与多层感知机（MLP）集成评分，国债采用28个数值因子的LambdaRank模型，分别选择得分排名前20\%的标的；黄金使用Au99.99现货。HMM或PPO先给出四类资产的建议比例，CVaR约束再根据风险上限、换手和集中度要求调整权重。风险优化分两步：先确定各类资产比例，再保持股票总比例不变，调整股票内部的分组权重。研究比较满仓股票、HMM-CVaR和PPO-CVaR，并加入A500指数、全部合格国债等权、黄金和现金各占25\%的基准。2024年1月至2026年9月共666个交易日，所有方案均扣除每边10 bp费用，PPO也在这一费率下重新训练。三种模型方案的年化收益分别为\FullAnnual、\HmmAnnual 和\PpoAnnual，夏普比率分别为\FullSharpe、\HmmSharpe 和\PpoSharpe；等权基准的年化收益为\BaseAnnual，夏普比率为\BaseSharpe。PPO-CVaR的夏普比率最高，相比满仓股票和HMM-CVaR，其较差交易日的平均损失更小；等权基准的尾部损失和最大回撤则更低。结果表明，较高收益、较高夏普和较小亏损并不总由同一种方案同时取得。
'''
    put('main.tex',main[:a]+abstract.rstrip()+main[b:])
    edit('background.tex','本文比较三种方案的收益、夏普比率和尾部风险，并结合各方案的实际持仓讨论结果。',
         '本文比较三种模型方案与四类等权基准的收益、夏普比率和尾部风险，并结合实际持仓讨论结果。')
    edit('methods.tex','国债采用LambdaRank模型，按同日发行期次的相对收益排序。八项数值因子及其定义见表\\ref{tab:bondfactors}。按发行期次归并，避免同一国债在不同市场重复入选。',
         '国债采用LightGBM实现的LambdaRank模型，用28个数值因子比较同一天不同国债的相对表现。因子分组见表\\ref{tab:bondfactors}。其中既有收益率、久期等基本信息，也有成交价与估值的差距、利率变化和不同长短窗口的价格变化。缺失值用训练期中位数填补，不再额外加入缺失标记列。同一期国债在不同市场的代码合并识别，避免重复入选。')
    p=DST/'methods.tex';s=p.read_text(encoding='utf-8');a=s.index('\\begin{table}',s.index('这一总收益口径'));b=s.index('\\end{table}',a)+len('\\end{table}')
    factors=r'''\begin{table}[htbp]\centering\small
\caption{国债排序模型的28个数值因子}\label{tab:bondfactors}
\begin{tabularx}{\textwidth}{p{25mm}rY}\toprule
类别&数量&因子内容与作用\\\midrule
原有基础因子&8&到期收益率、相对曲线利差、修正久期、凸性、20日估值动量与波动、20日成交天数、距上次成交日数；描述收益水平、利率敏感度和成交活跃程度。\\
成交与估值差距&5&成交全价相对估值全价的差距、该差距的5日和20日均值及变化；比较成交价格相对估值是偏高还是偏低。\\
利率与利差变化&8&5日和20日的个券收益率变化、相对曲线利差变化、同期限曲线利率变化，以及结合久期估计的价格影响。\\
不同长短窗口&4&5日、60日估值动量和波动；区分近期变化与较长时间的趋势。\\
期限与持有收益&3&剩余期限、预计5日票息收益、曲线不变时期限缩短带来的估计价格变化。\\\midrule
合计&28&只在国债之间排序，不把模型得分直接当作跨资产的预期收益。\\\bottomrule
\end{tabularx}
\end{table}'''
    put('methods.tex',s[:a]+factors+s[b:])
    edit('methods.tex','五状态HMM方案另保留落选国债的渐进减持部分，旧券只减持、不增持；PPO方案对当期入选国债等权配置。两者的区别体现在国债持仓延续方式，入选发行期次的排序依据保持相同。',
         'HMM和PPO方案都对当期入选国债等权配置。对于此前持有、现在落选的国债，两者均允许按原比例逐步减持，不再加仓，以免一次性卖出与换手上限冲突。因此，实际国债持仓中可能同时包含新入选国债和尚未退出的旧券。')
    edit('methods.tex','策略表现按扣费后日收益评价，三组净值均从1开始。','策略表现按扣费后日收益评价，三种模型方案和等权基准的净值均从1开始。')
    edit('experiment.tex','特征缺失通过训练期处理和缺失标记表达；',
         '股票特征沿用训练期处理和缺失标记；国债的28个数值因子用训练期中位数填补缺失，不增加缺失标记列；')
    edit('experiment.tex','黄金以Au99.99作为单一资产，与股票和国债按共同日期计算收益和风险。',
         '黄金以Au99.99作为单一资产，与股票和国债按共同日期计算收益和风险。等权基准的股票部分使用中证A500价格指数，国债部分使用本地沪深市场全部合格国债，不按因子得分挑选。')
    edit('experiment.tex','国债排序模型在2021—2023年开展滚动验证，2024—2026年评价采用截至2023年底估计的版本。',
         '国债排序模型在2021—2023年开展滚动验证，2024—2026年评价采用截至2023年底估计的28因子版本。')
    edit('experiment.tex','三个版本各使用20条完整历史轨迹，每条分别包含152、204和256次决策。',
         '三个版本均在28因子选债结果和每边10 bp费用下重新训练，各使用20条完整历史轨迹，每条分别包含152、204和256次决策。')
    p=DST/'experiment.tex';s=p.read_text(encoding='utf-8');a=s.index('\\subsection{三种方案的共同条件与差异}');b=s.index('\\subsection{评价指标}',a)
    comparison=r'''\subsection{三种模型与等权基准的比较设置}
实证区间为2024年1月2日至2026年9月30日，共666个共同交易日和142次周度决策。所有方案采用相同评价日期、信息截止和每边10 bp费用，持仓跨年延续。三种模型方案使用同一套股票因子得分；HMM-CVaR与PPO-CVaR还使用相同的28因子选债结果、历史情景和动态股债风险预算，主要区别是如何提出配置建议。

\begin{table}[htbp]\centering\footnotesize
\caption{三种模型与四类等权基准的比较设置}\label{tab:comparison}
\begin{tabularx}{\textwidth}{p{18mm}YYYY}\toprule
比较维度&等权基准&满仓股票&HMM-CVaR&PPO-CVaR\\\midrule
类别比例&股票、国债、黄金、现金各25\%目标&优选股票满仓目标&HMM状态概率决定建议比例&PPO学习四类建议比例\\
股票选择&A500指数代理&共同选股模型&共同选股模型&共同选股模型\\
股票内部&指数本身的结构&保持原选股比例&五组调权&五组调权\\
国债选择&全部合格国债等权&不配置&28因子筛选前20\%，新入选等权&同HMM方案\\
旧债处理&未成交则保留&不适用&只减不加，逐步退出&同HMM方案\\
黄金与现金&各25\%目标&仅剩余现金&Au99.99与现金&Au99.99与现金\\
CVaR约束&不施加&不施加&共同预算&共同预算\\
目标换手上限&不设&50\%&50\%&50\%\\\bottomrule
\end{tabularx}\end{table}

等权基准在每次周度调仓时恢复四类各25\%的目标。国债范围为本地沪深市场中已上市、未到期或摘牌、近20个观察日至少5日有成交的发行期次，同一期跨市场去重，每期约44至74只。这里的“全部”指满足上述条件的本地国债，并非全国所有存续国债。调仓之间持仓数量保持，价格变化、费用和未成交会使实际比例偏离25\%。

A500按指数点位模拟持有，费用按模拟份额的买卖金额计算。它是价格指数，不另计股票分红，也没有模拟ETF跟踪误差。发布前的指数历史属于回溯数据，本次只用于被动基准比较，不重新进入选股或PPO训练。

HMM-CVaR按市场状态提出股票建议比例，其余部分主要分配到国债与黄金；PPO把现金与其他资产一起学习。两者都经过CVaR层调整，也采用相同的旧债退出规则。等权基准不做这一步风险优化，用来观察简单固定配置的表现。比较结果同时反映选标的和分配比例的差异，不能把全部差距都归因于PPO。

模型评估采用历史样本外回测，训练与预测遵守相应时间边界，跟踪组合持仓的连续变化。评价区间已用于本项目的方法比较，本文将结果视为历史研究证据，而不作独立盲测推断。交易费用在净收益中扣除，未另外建立市场冲击成本函数。

'''
    put('experiment.tex',s[:a]+comparison+s[b:])
    results=r'''\section{实证结果}
\subsection{全期收益与风险}
表\ref{tab:full}列出四种方案扣费后的表现。满仓股票累计收益最高，为\FullCumulative；HMM-CVaR、PPO-CVaR和等权基准分别为\HmmCumulative、\PpoCumulative 和\BaseCumulative。年化收益的排序相同，说明在这段历史中，更多持有优选股票获得了较高收益。

\input{table-full.tex}

考虑收益波动后，排序有所不同。PPO-CVaR的夏普比率为\PpoSharpe，在四种方案中最高；HMM-CVaR、等权基准和满仓股票分别为\HmmSharpe、\BaseSharpe 和\FullSharpe。不过，等权基准的实现日CVaR$_{0.95}$为\BaseCvar，最大回撤为\BaseDrawdown，均小于PPO-CVaR的\PpoCvar 和\PpoDrawdown。PPO获得了更高收益和夏普，等权基准则承受了更小的尾部亏损和回撤。

\fig{nav_drawdown}{1}{三种模型与四类等权基准的累计净值和回撤}{fig:nav}

图\ref{fig:nav}中，满仓股票的净值上升最多，但下跌也更深。PPO的净值波动明显小于满仓股票和HMM，等权基准整体变化更平缓。四条曲线说明，最终赚得更多与持有过程中亏得更少，是两个不同的问题。

\subsection{尾部风险改善的幅度}
表\ref{tab:reduction}将PPO与其他方案逐一比较。PPO的实现日CVaR$_{0.95}$相对满仓股票降低\PpoFullCvarReduction，相对HMM降低\PpoHmmCvarReduction。但相对等权基准，PPO的尾部损失和最大回撤更高，因此不能把它概括为所有风险指标都最好。

\input{table-reduction.tex}

CVaR描述较差交易日平均亏损多少，最大回撤描述净值从此前高点到后续低点最多下降多少。两者都值得关注。HMM的Calmar比率为\HmmCalmar，高于PPO的\PpoCalmar，说明换一个风险衡量角度，方案之间的排序也会变化。

\subsection{分年表现与市场阶段}
表\ref{tab:annual}与图\ref{fig:annual}给出各年的比较。2024年，HMM累计收益22.41\%，PPO为19.45\%，等权基准为13.53\%。PPO夏普为2.3103，高于其他方案；等权基准的尾部损失和最大回撤更低。满仓股票虽然取得正收益，但这一年经历了最大的回撤。

2025年四种方案的收益均明显提高。满仓股票累计收益62.60\%，HMM为34.13\%，PPO为28.30\%，等权基准为18.25\%。PPO夏普达到3.5635，实现日CVaR$_{0.95}$为0.9782\%，这两项在当年均最好；等权基准的最大回撤仍较小。

\input{table-annual.tex}
\fig{annual}{1}{分年夏普比率、实现日CVaR$_{0.95}$与累计收益}{fig:annual}

2026年前九个月，满仓股票、HMM和PPO累计收益分别为10.47\%、3.81\%和3.09\%，等权基准为$-1.64\%$。这一阶段满仓股票夏普最高，PPO不再领先；等权基准的实现日CVaR$_{0.95}$为1.9065\%，略低于PPO的1.9595\%。因此，全期表现较好的方案，也不一定在每一年都占优。

\subsection{收益尾部与月度分布}
图\ref{fig:tail}左侧展示日收益中损失较大的部分，右侧把年化收益和波动放在一起。满仓股票的极端亏损最深，PPO与等权基准的曲线更接近。右图中，PPO以略高于等权基准的波动取得了更高年化收益，但两者并非使用相同的股票和国债名单。

\fig{tail_risk_return}{1}{四种方案的收益左尾与全期收益波动比较}{fig:tail}

33个评价月份中，满仓股票和HMM各有25个月收益为正，PPO有27个月，等权基准有21个月，月胜率分别为75.76\%、75.76\%、81.82\%和63.64\%。各月的收益幅度见图\ref{fig:monthly}。

\fig{monthly}{1}{四种方案扣费后的月度收益分布}{fig:monthly}

\subsection{资产配置与风险预算使用}
表\ref{tab:weights}与图\ref{fig:weights}给出实际持仓。满仓股票平均股票比例为\FullStock，HMM为\HmmStock，PPO为\PpoStock，等权基准为\BaseStock。PPO的国债、黄金和现金比例平均为30.75\%、25.74\%和22.12\%，整体更接近均衡配置；HMM仍以股票和国债为主。

\input{table-weights.tex}
\fig{weights}{1}{三种模型与等权基准的日终实际资产权重}{fig:weights}

HMM的日终股票比例在15.86\%至97.35\%之间变化，PPO在10.60\%至32.53\%之间变化。等权基准虽然每次都设定25\%目标，实际平均股票、国债、黄金和现金比例仍为24.98\%、26.13\%、25.07\%和23.82\%。这些差异来自持有期间的涨跌、费用以及部分国债未成交，并不表示基准主动判断了市场方向。

\input{table-risk.tex}

表\ref{tab:risk}区分目标、交易后和日终三个时点。HMM与PPO的142次目标配置及交易后组合均未超过共同风险预算。到日终，HMM有9个交易日高于当日参照，PPO为零。满仓股票不受CVaR约束，其超参照次数只说明较高股票仓位在同一风险标准下的位置。

\fig{daily_cvar}{1}{共同动态风险预算与三种模型的日终持仓情景CVaR}{fig:daily}

图\ref{fig:daily}比较三种模型的日终持仓情景CVaR与共同预算。满仓股票、HMM和PPO的平均值分别为\FullScenario、\HmmScenario 和\PpoScenario。这些数值是根据当时持仓和历史情景估计的风险；前文的实现日CVaR则来自已经发生的日收益。等权基准不参加这里的预算比较，其实际尾部损失已列入前面的四方案表格。

综合收益、风险和仓位看，PPO相对满仓股票与HMM减少了股票比例，也降低了尾部损失。相对简单等权，PPO提高了收益和夏普，但尾部损失与回撤没有进一步下降。这是本次完整配置方案的比较结果，选标的和动态调仓各自贡献多少，还需要更细的对照。
'''
    put('results.tex',results)
    p=DST/'conclusion.tex';s=p.read_text(encoding='utf-8');b=s.index('\\subsection{研究局限}')
    conclusion=r'''\section{结论与展望}
\subsection{结论}
本文把多因子筛选、动态配置与CVaR约束结合起来。股票沿用多模型评分，国债改用28个数值因子排序，HMM或PPO提出股票、国债、黄金与现金的配置比例，再由风险层调整权重。三种模型方案与四类等权基准在相同日期、每边10 bp费用下进行比较。

满仓股票年化收益最高，为\FullAnnual，但波动和回撤也最大。HMM-CVaR年化收益为\HmmAnnual，夏普为\HmmSharpe；PPO-CVaR年化收益为\PpoAnnual，夏普为\PpoSharpe。PPO的实现日CVaR$_{0.95}$相对满仓股票与HMM分别降低\PpoFullCvarReduction 和\PpoHmmCvarReduction。

加入简单等权基准后，结果更容易看清：PPO的年化收益和夏普高于基准，但基准的实现日CVaR$_{0.95}$和最大回撤更小。因而，PPO的主要表现是提高了本次全期比较中的收益效率，而不是把所有风险都降到最低。分年结果也说明，这种优势并非每年都相同。

'''
    s=conclusion+s[b:]
    a=s.index('三种方案的平均股票权重');b=s.index('\n\n本研究按各决策时点',a)
    s=s[:a]+r'''四种方案使用的资产和股票比例不同。满仓股票、HMM、PPO和等权基准的平均股票比例分别为99.65\%、50.28\%、21.39\%和24.98\%。HMM与PPO共用风险预算、选债结果和旧债退出规则，主要区别是配置建议的形成方式；等权基准则使用A500和全部合格国债。PPO与基准的差距同时包含选标的和调仓的作用，不能直接当作PPO算法本身的贡献。A500发布前的历史为回溯数据，本文只把它用于被动基准比较。
'''.rstrip()+s[b:]
    s=s.replace('每边 5 bp','每边 10 bp').replace('在股票比例接近时，PPO是否仍比简单配置获得更高夏普和更低CVaR？',
        '在股票和国债名单相同、股票比例也接近时，PPO是否仍比简单配置获得更高夏普和更低CVaR？')
    put('conclusion.tex',s)
    # New pagination will be audited before generating the exact header map.
    put('headers.tex',r'\newcommand{\reportheader}{\rightmark}'+'\n')


def figures(reports,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
    colors=['#333333','#B66B45','#416B9C','#16837A'];styles=['--','-','-.','-']
    asset_colors=['#446D98','#6AA99B','#D5AF59','#DDE3E9']
    dst=DST/'figures'
    def export(fig,name):
        for extension in ['pdf','png']:fig.savefig(dst/f'{name}.{extension}',dpi=300,facecolor='white')
        plt.close(fig)
    def clean(ax):ax.grid(axis='y',color='#e2e7eb',lw=.6);ax.set_axisbelow(True)
    def dates(ax):ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    def legend(fig):
        fig.legend([Line2D([0],[0],color=c,lw=1.6,ls=ls) for c,ls in zip(colors,styles)],list(NAMES.values()),
            loc='outside upper center',ncol=4,frameon=False,fontsize=8.5)
    with plt.rc_context({'font.family':'Microsoft YaHei','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b9c4cc','axes.linewidth':.6,
        'axes.unicode_minus':False,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42}):
        fig,axs=plt.subplots(2,1,figsize=(7.6,4.8),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1.4,1]});legend(fig)
        for (k,d),c,ls in zip(data.items(),colors,styles):
            ts=pd.to_datetime(['2023-12-29',*d.time.dt.strftime('%Y-%m-%d')]);v=np.r_[1.,d.nav/1e8]
            axs[0].plot(ts,v,c=c,ls=ls,lw=1.25);axs[1].plot(ts,(v/np.maximum.accumulate(v)-1)*100,c=c,ls=ls,lw=1.1)
        axs[0].set_ylabel('净值（初始＝1）');axs[1].set_ylabel('回撤 / %')
        for a in axs:clean(a)
        dates(axs[1]);export(fig,'nav_drawdown')
        fig,axs=plt.subplots(1,3,figsize=(7.6,3.05),layout='constrained');legend(fig)
        for ax,field,title,scale in zip(axs,['sharpe','cvar95','cumulative_return'],['(a) 夏普比率',r'(b) 实现日 CVaR$_{0.95}$ / %','(c) 累计收益 / %'],[1,100,100]):
            for i,(k,c) in enumerate(zip(NAMES,colors)):
                ax.bar(np.arange(3)+(i-1.5)*.19,[reports[k]['annual'][str(y)][field]*scale for y in [2024,2025,2026]],width=.18,color=c)
            ax.set_xticks(range(3),['2024','2025','2026*']);ax.set_title(title,loc='left',fontsize=9);clean(ax);ax.axhline(0,color='#aaa',lw=.5)
        export(fig,'annual')
        fig,axs=plt.subplots(1,2,figsize=(7.6,3.65),layout='constrained');legend(fig)
        offsets=[(-6,-18),(0,10),(0,9),(12,12)]
        for (k,d),c,ls,off in zip(data.items(),colors,styles,offsets):
            ret=np.sort(d.return_net)*100;prob=(np.arange(len(ret))+.5)/len(ret)*100
            axs[0].plot(prob,ret,c=c,ls=ls,lw=1.2)
            v=reports[k]['full'];x=v['volatility']*100;y=v['annual_return']*100
            axs[1].scatter(x,y,c=c,s=45,zorder=3);axs[1].annotate(NAMES[k],(x,y),xytext=off,textcoords='offset points',ha='center',fontsize=8,color=c)
        tail_min=min(d.return_net.min()*100 for d in data.values())
        axs[0].set(xlim=(0,10),ylim=(tail_min-.5,.5),xlabel='从最差日收益起的样本占比 / %',ylabel='净日收益 / %');axs[0].axvline(5,color='#aaa',ls='--',lw=.7)
        axs[1].set(xlim=(0,38),ylim=(0,38),xlabel='年化波动 / %',ylabel='年化收益 / %')
        for a in axs:clean(a)
        export(fig,'tail_risk_return')
        fig,axs=plt.subplots(3,1,figsize=(7.6,5.35),layout='constrained')
        vals=[v*100 for r in reports.values() for v in r['monthly_returns'].values()];lim=max(abs(min(vals)),abs(max(vals)))
        cmap=LinearSegmentedColormap.from_list('monthly',['#ad5c50','#fafafa','#267e78']);cmap.set_bad('#eeeeee')
        norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
        for ax,year in zip(axs,['2024','2025','2026']):
            a=np.array([[reports[k]['monthly_returns'].get(f'{year}{m:02}',np.nan)*100 for m in range(1,13)] for k in NAMES])
            im=ax.imshow(a,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
            ax.set_yticks(range(4),NAMES.values());ax.set_xticks(range(12),[f'{m}月' for m in range(1,13)])
            ax.set_title(year+('（截至9月）' if year=='2026' else ''),loc='left');ax.tick_params(axis='y',labelsize=8)
            for row in range(4):
                for col in range(12):
                    v=a[row,col];label='—' if not np.isfinite(v) else ('0.0' if abs(v)<.05 else f'{v:.1f}')
                    ax.text(col,row,label,ha='center',va='center',fontsize=6.8,color='white' if np.isfinite(v) and abs(v)>lim*.65 else '#333333')
        fig.colorbar(im,ax=axs,shrink=.8,pad=.02,label='月收益 / %');export(fig,'monthly')
        fig,axs=plt.subplots(4,1,figsize=(7.6,6.4),sharex=True,layout='constrained')
        fig.legend([Patch(fc=c) for c in asset_colors],['股票','国债','黄金','现金'],loc='outside upper center',ncol=4,frameon=False)
        for ax,(k,d) in zip(axs,data.items()):
            cats=np.array(d.categories.tolist()).T*100
            ax.stackplot(d.time,cats,colors=asset_colors,linewidth=0)
            ax.set(ylim=(0,100),yticks=[0,50,100],ylabel='权重 / %')
            ax.set_title(NAMES[k]+f'  ·  平均股票 {cats[0].mean():.2f}%',loc='left',fontsize=9)
        dates(axs[-1]);export(fig,'weights')
        fig,axs=plt.subplots(3,1,figsize=(7.6,4.5),sharex=True,sharey=True,layout='constrained')
        ymax=max(max(data[k].current_cvar.max(),data[k].budget.max()) for k in ['full_q5','hmm_cvar','ppo_cvar'])*105
        fig.legend([Line2D([0],[0],color='#16837A'),Line2D([0],[0],color='#333333',ls='--')],
                   ['日终持仓情景CVaR','共同风险预算'],loc='outside upper center',ncol=2,frameon=False,fontsize=9)
        for ax,k,c in zip(axs,['full_q5','hmm_cvar','ppo_cvar'],colors[1:]):
            d=data[k];risk=d.current_cvar.to_numpy()*100;budget=d.budget.to_numpy()*100
            ax.plot(d.time,risk,c=c,lw=.9);ax.plot(d.time,budget,c='#333333',ls='--',lw=.9)
            ax.fill_between(d.time,risk,budget,where=risk>budget+2e-4,color='#cf7969',alpha=.25)
            ax.set(ylim=(0,ymax),ylabel='情景损失 / %');ax.set_title(NAMES[k]+f"  ·  高于预算 {reports[k]['full']['risk_breach_days']} / 666日",loc='left',fontsize=9);clean(ax)
        dates(axs[-1]);export(fig,'daily_cvar')
    save(OUT/'figure-provenance.json',dict(source_ledgers={k:str(p/'ledger.jsonl') for k,p in PATHS.items()},
        normalization='NAV/100000000; initial point=1',smoothing=False,confidence=.95,
        daily_scenario_chart='three model accounts only; benchmark scenario risk not computed',matplotlib=matplotlib.__version__))


if __name__=='__main__':
    reports,data,steps=prepare();tables(reports,data,steps);text(reports,data);figures(reports,data)
    # Preserve all unrelated theoretical formulas and bibliography exactly.
    for name in ['theory.tex','references.tex']:assert (SRC/name).read_bytes()==(DST/name).read_bytes()
    pattern=re.compile(r'\\begin\{equation\}.*?\\end\{equation\}',re.S)
    for p in SRC.glob('*.tex'):assert pattern.findall(p.read_text(encoding='utf-8'))==pattern.findall((DST/p.name).read_text(encoding='utf-8')),p.name
    diff=[]
    for p in SRC.glob('*.tex'):diff.extend(difflib.unified_diff(p.read_text(encoding='utf-8').splitlines(True),(DST/p.name).read_text(encoding='utf-8').splitlines(True),fromfile='Word修订/'+p.name,tofile='28因子10bp/'+p.name))
    (OUT/'source-changes.diff').write_text(''.join(diff),encoding='utf-8')
    save(DST/'sources.json',read(OUT/'report-evidence.json'))
    print('Prepared report sources and six result figures; no training or backtest.')
