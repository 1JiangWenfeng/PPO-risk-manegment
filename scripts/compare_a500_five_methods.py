"""Read-only comparison of A500 and four frozen 10bp accounts."""
from pathlib import Path
from datetime import datetime
import json,sys
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from report_joint_bond_selection import digest,read,verify_files,performance
from report_three_methods import extra_metrics

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/joint-ppo/equal25-a500-all-bonds-v1'
RUN=ROOT/'artifacts/joint-ppo/ten-bp-v4'
OUT=ROOT/'artifacts/joint-ppo/a500-five-methods-v1'
INDEX=ROOT.parent/'数据/01_A500_Index_Daily.xlsx'
LABELS={'a500':'A500价格指数','equal25':'四类等权（10bp）','full_q5':'满仓股票（10bp）',
        'hmm_cvar':'HMM-CVaR（10bp）','ppo_cvar':'PPO-CVaR（10bp）'}
PATHS={'equal25':BASE,'full_q5':RUN/'full_q5_10bp/capital_100m/full_q5',
       'hmm_cvar':RUN/'hmm_10bp/capital_100m/hmm_cvar','ppo_cvar':RUN/'retrained_ppo_10bp/capital_100m/ppo_cvar'}
INITIAL=1e8

def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def summary(rows):
    full=performance(rows);monthly=extra_metrics(rows,full);annual={}
    for year in (2024,2025,2026):
        part=[d for d in rows if d['date']//10000==year]
        annual[str(year)]=performance(part);extra_metrics(part,annual[str(year)])
    return dict(full=full,annual=annual,monthly_returns=monthly)
def benchmark_rows(dates,nav,fee=0):
    ret=nav/np.r_[INITIAL,nav[:-1]]-1
    return [dict(date=int(date),nav=float(v),return_net=float(r),fee=fee if i==0 else 0.,excess=0.,
                 categories=[1.,0.,0.,0.],gross_turnover=(1/(1+.001) if fee else 0) if i==0 else 0.,
                 requests=int(i==0 and fee>0),unfilled=0) for i,(date,v,r) in enumerate(zip(dates,nav,ret))]

def figures(navs,relative):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter
    colors=['#333333','#8663A8','#B46B42','#416B9C','#16837A']
    styles=['--',':','-','-.','-']
    dates=pd.to_datetime(navs.date.astype(str))
    with plt.rc_context({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
         'axes.spines.right':False,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig,axs=plt.subplots(2,1,figsize=(11,7.5),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[2.2,1]})
        for (key,label),c,ls in zip(LABELS.items(),colors,styles):
            v=navs[key].to_numpy()
            axs[0].plot(dates,v,c=c,ls=ls,lw=1.65,label=label)
            axs[1].plot(dates,v/np.maximum.accumulate(v)-1,c=c,ls=ls,lw=1.2)
        axs[0].set_title('A500与四种配置方案：样本外净值比较',loc='left',fontsize=15,pad=14)
        axs[0].set_ylabel('累计净值（起点＝1）');axs[0].legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
        axs[1].set_ylabel('回撤');axs[1].yaxis.set_major_formatter(PercentFormatter(1))
        axs[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        axs[1].set_xlabel('2024-01-02—2026-09-30 · 666个共同交易日\nA500为不扣费的价格指数；其余四组每边10bp，持仓跨年连续',fontsize=9)
        for ax in axs:ax.grid(axis='y',color='#e1e5e9',lw=.6);ax.margins(x=.01)
        for ext in ['png','pdf','svg']:fig.savefig(OUT/f'A500与四组策略净值及回撤.{ext}',dpi=300,facecolor='white')
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(10.5,4.6),layout='constrained')
        for (key,label),c,ls in zip(list(LABELS.items())[1:],colors[1:],styles[1:]):
            ax.plot(dates,navs[key]/navs.a500,c=c,ls=ls,lw=1.5,label=label)
        ax.axhline(1,c='#555',ls='--',lw=.8);ax.legend(frameon=False,ncol=2,fontsize=9)
        ax.set_title('相对A500的净值比值',loc='left',fontsize=14)
        ax.set_ylabel('策略净值 ÷ A500净值');ax.set_xlabel('高于1表示累计表现超过A500；不等同风险相同')
        ax.grid(axis='y',color='#e1e5e9',lw=.6);ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        for ext in ['png','pdf','svg']:fig.savefig(OUT/f'相对A500净值.{ext}',dpi=300,facecolor='white')
        plt.close(fig)
    save(OUT/'figure-provenance.json',dict(source='normalized-nav.csv',smoothing=False,normalization='all initial points 20231229=1',
        index='close_t / close_20231229',peers='NAV / 100000000',relative='strategy normalized NAV / A500 normalized index',
        dates=666,matplotlib=matplotlib.__version__))

def report(comp,relative,sensitivity):
    lines=['# A500与四组10bp策略的样本外比较','',
     '评价区间：2024-01-02至2026-09-30，共666个共同交易日。股票、国债模型沿用当前报告版本：国债28个数值因子、训练期中位数填补、无额外缺失标记；HMM五状态偏好；PPO三状态输入、128—64隐藏层，采用在10bp环境完成年度重训的结果。原四组不重跑、不重训。','',
     'A500主基准使用价格指数，不扣交易费，2023-12-29收盘归一为1，因此包含2024-01-02当日指数涨跌。四组策略维持实际每边10bp费用和原执行时点，首次建仓在2024-01-02收盘。另提供同日收盘买入、扣10bp后长期持有的指数代理，仅用于观察起始持仓时点与费用的影响。期末均不强制清仓。','',
     '## 全期收益与风险','',
     '|方法|累计收益|年化收益|年化波动|夏普|日CVaR95|最大回撤幅度|Calmar|月胜率|最差单日|',
     '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in LABELS.items():
        v=comp[k]['full'];lines.append(f"|{label}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['volatility']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|{v['calmar']:.4f}|{v['monthly_win_rate']:.2%}|{v['worst_daily_return']:.2%}|")
    lines+=['','年化按252日；夏普使用零无风险利率与日收益样本标准差；CVaR为最差5%日损失的分数尾部均值，回撤为正的损失幅度；月胜率覆盖33个月。','',
      '## 相对A500','',
      '|方法|累计收益差/百分点|年化收益差/百分点|相对净值累计收益|年化跟踪误差|信息比率|市场Beta|与A500相关性|',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in relative.items():
        lines.append(f"|{LABELS[k]}|{v['cumulative_return_difference']*100:.2f}|{v['annual_return_difference']*100:.2f}|{v['relative_wealth_return']:.2%}|{v['tracking_error']:.2%}|{v['information_ratio']:.4f}|{v['beta']:.4f}|{v['correlation']:.4f}|")
    lines+=['','收益差为策略收益减指数收益。相对净值累计收益为“策略终值÷A500终值−1”，与收益率相减不同。信息比率为日超额收益均值×252除以年化跟踪误差；Beta为日收益协方差除以A500日收益方差。它们描述相对表现，不是独立选股能力或因果贡献的证明。']
    for year in ('2024','2025','2026'):
        lines+=['',f'## {year}'+('（截至9月30日）' if year=='2026' else ''),'',
         '|方法|区间收益|年化收益|年化波动|夏普|日CVaR95|最大回撤幅度|','|---|---:|---:|---:|---:|---:|---:|']
        for k,label in LABELS.items():
            v=comp[k]['annual'][year];lines.append(f"|{label}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['volatility']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|")
    lines+=['','分年回撤在该年段重新建立峰值；原实际持仓跨年延续。2026不是完整年度。','',
     '## A500买入持有的补充比较','',
     '|口径|累计收益|年化收益|夏普|日CVaR95|最大回撤幅度|','|---|---:|---:|---:|---:|---:|']
    for label,v in [('A500价格指数（主基准）',comp['a500']['full']),('2024-01-02收盘买入，扣10bp后持有',sensitivity['full'])]:
        lines.append(f"|{label}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|")
    lines+=['','买入持有代理在首日收盘以可用净值÷(1+0.001)配置指数，其后不调仓，也不扣每日费用或虚构周度重复交易。首日仅有建仓费用，不赚取当日收盘前的指数涨跌；期末不卖出，因此不扣期末卖出费。两口径的差异同时包含买入时点与一次买入费用。','',
     '## 数据与解释','',
     '- A500来源：`E:/AI+风险管理/数据/01_A500_Index_Daily.xlsx`，`A500_Index_Daily`表，`000510.CSI`、`close`列，文件标注同花顺iFinD。本地文件原SHA匹配，评价日期无缺失、无补值。',
     '- A500为价格指数，发布前历史含回溯值；它不是可直接购买的ETF，不包含ETF跟踪误差或单独追加的分红。仅用于被动基准，不输入模型训练。',
     '- 四类等权：A500、全部本地沪深合格国债等权、Au99.99、现金，每次周度目标各25%；实际持仓随价格和执行变化。',
     '- 满仓股票为模型选出的前20%股票，不是全市场或A500成分股等权。不同资产池、股票仓位与交易规则共同影响比较。',
     '- 本次仅新增指数基准统计及买入持有代理，保留四组历史结果、模型和原报告。所有指标已按共同日期重算。完整精度、逐日收益、净值、来源和图形见本次运行目录。','',
     '![净值与回撤](../artifacts/joint-ppo/a500-five-methods-v1/A500与四组策略净值及回撤.png)','',
     '![相对A500净值](../artifacts/joint-ppo/a500-five-methods-v1/相对A500净值.png)']
    (ROOT/'docs/A500与四组10bp策略样本外对比.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run():
    counts={str(p.relative_to(ROOT)):verify_files(p) for p in (BASE,RUN)}
    source_sha=digest(INDEX);assert source_sha==read(BASE/'source.json')['inputs'][str(INDEX)]
    OUT.mkdir(parents=True,exist_ok=False)
    old=read(BASE/'comparison.json');rows={};comp={};navs=pd.read_csv(BASE/'normalized-nav.csv')
    assert len(navs)==667 and int(navs.date.iloc[0])==20231229
    dates=navs.date.iloc[1:].to_numpy();assert dates[0]==20240102 and dates[-1]==20260930
    for key,path in PATHS.items():
        slim=[];previous=INITIAL
        for line in (path/'ledger.jsonl').open(encoding='utf-8'):
            d=json.loads(line);gross=sum(abs(t['filled_delta']*t['price']) for t in d['trades'])
            slim.append({**{k:d[k] for k in ('date','nav','return_net','fee','categories')},'excess':0.,
                         'gross_turnover':gross/previous,'requests':sum(abs(t['requested_delta'])>1e-7 for t in d['trades']),
                         'unfilled':sum(abs(t['unfilled_delta'])>1e-7 for t in d['trades'])})
            np.testing.assert_allclose(d['nav']/previous-1,d['return_net'],atol=1e-12,rtol=0);previous=d['nav']
        assert [r['date'] for r in slim]==dates.tolist()
        np.testing.assert_allclose(navs[key].iloc[1:],[r['nav']/INITIAL for r in slim],rtol=1e-12)
        rows[key]=slim;comp[key]=summary(slim)
        for sec,vals in [('full',comp[key]['full']),*comp[key]['annual'].items()]:
            orig=old[key]['full'] if sec=='full' else old[key]['annual'][sec]
            for metric in ('cumulative_return','annual_return','volatility','sharpe','cvar95','maximum_drawdown','calmar','monthly_win_rate','fees'):
                np.testing.assert_allclose(vals[metric],orig[metric],rtol=1e-10,atol=1e-8)
        # Shared risk budget is not computed for A500/equal25; avoid artificial breach zeroes.
        for v in [comp[key]['full'],*comp[key]['annual'].values()]:v['risk_breach_days']=None
    w=load_workbook(INDEX,read_only=True,data_only=True);index={}
    for r in w['A500_Index_Daily'].values:
        if isinstance(r[0],datetime):
            day=int(r[0].strftime('%Y%m%d'));assert day not in index
            index[day]=float(r[5])
    w.close();p=np.array([index[int(d)] for d in navs.date]);assert np.isfinite(p).all() and (p>0).all()
    assert sorted(d for d in index if dates[0]<=d<=dates[-1])==dates.tolist(), 'calendar mismatch'
    navs.insert(1,'a500',p/p[0]);rows['a500']=benchmark_rows(dates,p[1:]/p[0]*INITIAL)
    comp={'a500':summary(rows['a500']),**comp}
    for v in [comp['a500']['full'],*comp['a500']['annual'].values()]:v['risk_breach_days']=None
    fee=INITIAL*.001/1.001;buy_nav=INITIAL/1.001*p[1:]/p[1]
    sensitivity=summary(benchmark_rows(dates,buy_nav,fee))
    assert abs(buy_nav[0]+fee-INITIAL)<1e-7
    expected_terminal=INITIAL/1.001/index[20240102]*index[20260930]
    np.testing.assert_allclose(buy_nav[-1],expected_terminal,rtol=1e-12)
    sensitivity['full']['risk_breach_days']=None
    for v in sensitivity['annual'].values():v['risk_breach_days']=None
    rets=pd.DataFrame({'date':dates,**{k:[r['return_net'] for r in rows[k]] for k in LABELS}})
    b=rets.a500.to_numpy();relative={}
    for key in PATHS:
        r=rets[key].to_numpy();excess=r-b;te=excess.std(ddof=1)*np.sqrt(252)
        relative[key]=dict(cumulative_return_difference=comp[key]['full']['cumulative_return']-comp['a500']['full']['cumulative_return'],
          annual_return_difference=comp[key]['full']['annual_return']-comp['a500']['full']['annual_return'],
          relative_wealth_return=float(navs[key].iloc[-1]/navs.a500.iloc[-1]-1),tracking_error=float(te),
          information_ratio=float(excess.mean()*252/te),beta=float(np.cov(r,b,ddof=1)[0,1]/b.var(ddof=1)),
          correlation=float(np.corrcoef(r,b)[0,1]))
    for key in LABELS:np.testing.assert_allclose(np.cumprod(1+rets[key]),navs[key].iloc[1:],rtol=1e-10)
    save(OUT/'comparison.json',comp);save(OUT/'relative-to-a500.json',relative);save(OUT/'a500-buy-hold-10bp.json',sensitivity)
    save(OUT/'a500-buy-hold-ledger.json',benchmark_rows(dates,buy_nav,fee))
    navs.to_csv(OUT/'normalized-nav.csv',index=False,encoding='utf-8-sig');rets.to_csv(OUT/'daily-returns.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(date=int(d),close=float(v)) for d,v in zip(navs.date,p)]).to_csv(OUT/'a500-close.csv',index=False,encoding='utf-8-sig')
    flat=[]
    for k,a in comp.items():
        for period,v in [('full',a['full']),*a['annual'].items()]:
            flat.append(dict(method=LABELS[k],period=period,**{f:x for f,x in v.items() if not isinstance(x,(list,dict))}))
    pd.DataFrame(flat).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(method=LABELS[k],**v) for k,v in relative.items()]).to_csv(OUT/'relative-metrics.csv',index=False,encoding='utf-8-sig')
    save(OUT/'protocol.json',dict(index_path=str(INDEX),index_sha256=source_sha,index_sheet='A500_Index_Daily',index_code='000510.CSI',
        field='close',index_normalization_date=20231229,index_primary_cost=0,peer_cost_per_side=.001,
        sensitivity='buy at first evaluation close; fee-funded .001, no terminal liquidation',
        peer_paths={k:str(p) for k,p in PATHS.items()},verified_manifests=counts,
        peer_manifest_sha256={str(p):digest(p/'complete.json') for p in (BASE,RUN)},script_sha256=digest(Path(__file__)),
        common_days=666,all_index_dates_present=True,imputation=False,new_training=False,report_pdf_changed=False))
    figures(navs,relative);report(comp,relative,sensitivity)
    assert digest(INDEX)==source_sha
    save(OUT/'complete.json',dict(status='completed_research_unverified',days=666,peers_recomputed=True,
        index_and_peer_calendar_equal=True,source_unchanged=True,files={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))
    print(json.dumps({k:v['full'] for k,v in comp.items()},ensure_ascii=False,indent=2))

if __name__=='__main__':run()
