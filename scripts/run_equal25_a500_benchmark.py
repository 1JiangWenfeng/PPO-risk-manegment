"""Causal weekly A500/all-eligible-treasury/Au/cash benchmark, frozen peers."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import polars as pl
from openpyxl import load_workbook
from cvar_portfolio.treasury_top10.data import load_market
from cvar_portfolio.treasury_top10.panel import _representatives
from cvar_portfolio.multiasset_ppo.joint_market import JointMarket, read_gold
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order, mark_weights
from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from report_joint_bond_selection import digest, read, verify_files, performance
from report_three_methods import extra_metrics

SOURCE = ROOT/'artifacts/joint-ppo/ten-bp-v4'
INDEX = '000510.CSI'
GOLD = 'Au99.99'
INITIAL = 100_000_000.
CFG = dict(cost_per_side=.001, unit_step=1e-8)
ACCOUNTS = {
    'full_q5': SOURCE/'full_q5_10bp/capital_100m/full_q5',
    'hmm_cvar': SOURCE/'hmm_10bp/capital_100m/hmm_cvar',
    'ppo_cvar': SOURCE/'retrained_ppo_10bp/capital_100m/ppo_cvar',
}
LABELS = {'equal25': '四类等权基准', 'full_q5': '满仓股票',
          'hmm_cvar': 'HMM-CVaR', 'ppo_cvar': 'PPO-CVaR'}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def append(path, value):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')


def candidates(market, cutoff):
    """All issues passing the existing 20-day/5-trade rule, no label or score."""
    history = np.isfinite(market.traded[:cutoff+1])
    count = history[max(0, cutoff-19):].sum(axis=0)
    recent = np.max(np.where(history, np.arange(cutoff+1)[:, None], -1), axis=0)
    day = np.datetime64(market.dates[cutoff])
    eligible = ((market.listed <= day) & (market.maturity > day)
                & (np.isnat(market.delisted) | (market.delisted > day)) & (count >= 5))
    return list(_representatives(market, np.flatnonzero(eligible), count, recent))


class BenchmarkMarket:
    """Reuse exact treasury marks/trades/events; expose index as synthetic units."""
    def __init__(self, bonds, dates, index, gold):
        self.bonds = SimpleNamespace(market=bonds)
        self.bond_columns = {c:i for i,c in enumerate(bonds.codes)}
        self.events = bonds.events
        self.dates, self.index, self.spot = dates, index, gold

    def marks(self, day, codes):
        result = JointMarket.marks(self, day, [c for c in codes if c != INDEX])
        if INDEX in codes:
            result[INDEX] = float(self.index[day])
        return result

    def trading(self, day, codes):
        marks, close, buy, sell = JointMarket.trading(self, day, [c for c in codes if c != INDEX])
        if INDEX in codes:
            marks[INDEX] = close[INDEX] = float(self.index[day])
            buy[INDEX] = sell[INDEX] = True
        return marks, close, buy, sell

    @property
    def base(self):
        # JointMarket only asks the base about ordinary stocks/ETFs, absent here.
        def empty(day, codes):
            assert not codes
            return {}
        return SimpleNamespace(quotes=empty, flags=lambda day,codes:(empty(day,codes),{}))


def accounting_audit(path):
    """Independent ledger reconstruction, including contract cashflows and fees."""
    units, cash, previous, rows, max_error = {}, INITIAL, INITIAL, [], 0.
    for line in path.open(encoding='utf-8'):
        d = json.loads(line)
        for e in d['cashflows']:
            assert abs(units[e['code']]-e['units']) < 1e-7
            assert abs(e['credit']-e['units']*e['amount']) < 1e-6
            cash += e['credit']
            if e['kind'] == 'principal': del units[e['code']]
        fee, gross = 0., 0.
        for t in d['trades']:
            value = t['filled_delta']*t['price']
            cost = abs(value)*CFG['cost_per_side']
            assert abs(cost-t['fee']) < 1e-8
            cash -= value+cost
            if t['filled_delta']: units[t['code']] = units.get(t['code'],0.)+t['filled_delta']
            fee += cost
            gross += abs(value)
        units = {c:u for c,u in units.items() if u > 0}
        assert units.keys() == d['units'].keys()
        assert max((abs(u-d['units'][c]) for c,u in units.items()), default=0.) < 1e-7
        nav = math.fsum([cash, *(u*d['markets'][c] for c,u in units.items())])
        error = max(abs(nav-d['nav']),abs(cash-d['cash']),abs(fee-d['fee']))
        assert error < 1e-4, (d['date'],error)
        r = nav/previous-1
        assert abs(r-d['return_net']) < 1e-11
        values = [units.get(INDEX,0.)*d['markets'].get(INDEX,0.),
                  math.fsum(u*d['markets'][c] for c,u in units.items() if c not in (INDEX,GOLD)),
                  units.get(GOLD,0.)*d['markets'].get(GOLD,0.), cash]
        np.testing.assert_allclose(np.asarray(values)/nav,d['categories'],rtol=0,atol=1e-12)
        rows.append(dict(date=d['date'],nav=nav,return_net=r,fee=fee,excess=0.,
                         categories=d['categories'],gross_turnover=gross/previous,
                         requests=len([t for t in d['trades'] if abs(t['requested_delta'])>1e-7]),
                         unfilled=sum(abs(t['unfilled_delta'])>1e-7 for t in d['trades'])))
        previous = nav
        max_error = max(error,max_error)
    assert len(rows)==666
    return rows,max_error


def summarize(rows):
    result = dict(full=performance(rows),annual={})
    result['monthly_returns'] = extra_metrics(rows,result['full'])
    for year in (2024,2025,2026):
        part = [d for d in rows if d['date']//10000==year]
        result['annual'][str(year)] = performance(part)
        extra_metrics(part,result['annual'][str(year)])
    return result


def render(output, comparison, navs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter
    colors = ['#333333','#D55E00','#0072B2','#008060']
    styles = ['--','-', '-.', '-']
    with plt.rc_context({'font.family':'Microsoft YaHei','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig,(ax,ddax)=plt.subplots(2,1,figsize=(11.2,7.6),sharex=True,
                                  gridspec_kw={'height_ratios':[2.4,1]},layout='constrained')
        dates=pd.to_datetime(navs['date'].astype(str))
        for (key,label),color,style in zip(LABELS.items(),colors,styles):
            v=navs[key].to_numpy()
            ax.plot(dates,v,label=label,color=color,ls=style,lw=1.7 if key!='equal25' else 2.1)
            ddax.plot(dates,v/np.maximum.accumulate(v)-1,color=color,ls=style,lw=1.25)
        ax.set_title('四类等权基准与三种策略：样本外净值比较',loc='left',pad=14,fontsize=15)
        ax.set_ylabel('累计净值（初始值＝1）')
        ax.axhline(1,color='#999999',lw=.6)
        ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=10)
        ddax.set_ylabel('回撤')
        ddax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ddax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
        ddax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        for a in (ax,ddax):
            a.grid(axis='y',color='#dddddd',lw=.6)
            a.margins(x=.015)
        ddax.set_xlabel('2024-01-02—2026-09-30 · 每边10bp · 周度调仓\n基准：A500指数代理、沪深合格国债等权、Au99.99、现金，各25%目标仓位',fontsize=10)
        for ext in ('png','pdf','svg'):
            fig.savefig(output/f'净值与回撤对比.{ext}',dpi=300,facecolor='white')
        plt.close(fig)
    save(output/'figure-provenance.json',dict(source='normalized-nav.csv',normalization='NAV / 100000000; initial point 2023-12-29 = 1',
        smoothing=False,dates=666,outputs=['png','pdf','svg'],matplotlib_version=matplotlib.__version__))


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    verify_files(SOURCE)
    inputs=[ROOT.parent/'数据'/n for n in ('01_A500_Index_Daily.xlsx','02_国债资产.zip','03_黄金资产.zip')]
    before={str(p):digest(p) for p in inputs}
    paths=[Path(__file__),ROOT/'src/cvar_portfolio/multiasset_ppo/joint_market.py',
           ROOT/'src/cvar_portfolio/multiasset_ppo/joint_environment.py',
           ROOT/'src/cvar_portfolio/q5_multiasset/execution.py',
           ROOT/'src/cvar_portfolio/q5_four_bucket/allocation.py',
           ROOT/'src/cvar_portfolio/treasury_top10/data.py',ROOT/'src/cvar_portfolio/treasury_top10/panel.py',
           ROOT/'scripts/report_joint_bond_selection.py',ROOT/'scripts/report_three_methods.py']
    save(output/'source.json',dict(inputs=before,code={str(p):digest(p) for p in paths},peer_manifest=digest(SOURCE/'complete.json')))
    bonds=load_market(inputs[1])
    dates=np.array([int(d.strftime('%Y%m%d')) for d in bonds.dates])
    positions={int(d):i for i,d in enumerate(dates)}
    workbook=load_workbook(inputs[0],read_only=True,data_only=True)
    index={int(r[0].strftime('%Y%m%d')):float(r[5]) for r in workbook['A500_Index_Daily'].values if isinstance(r[0],datetime)}
    workbook.close()
    prices=np.array([index.get(int(d),np.nan) for d in dates])
    gold=read_gold(inputs[2],dates)
    market=BenchmarkMarket(bonds,dates,prices,gold)
    peer_steps=[json.loads(s) for s in (ACCOUNTS['ppo_cvar']/'decisions.jsonl').open(encoding='utf-8')]
    schedule={int(d['order']['execution_date']):d for d in peer_steps}
    assert len(schedule)==142
    prior=peer_steps[0]['signal_date']
    state=AccountState(prior,{},INITIAL,INITIAL)
    # Candidate-panel equality checks ensure the universe matches the existing model's input pool.
    panel=pl.read_parquet(ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input/candidate-panel.parquet',columns=['session','column'])
    pool={int(k[0]):set(g['column'].to_list()) for k,g in panel.group_by('session')}
    periods=np.flatnonzero((dates>=20240102)&(dates<=20260930))
    assert len(periods)==666
    assert np.isfinite(prices[positions[peer_steps[0]['cutoff']]:periods[-1]+1]).all()
    save(output/'protocol.json',dict(capital=INITIAL,cost_per_side=.001,unit_step=1e-8,weights=[.25]*4,
        rebalance='same 142 weekly execution dates as peers; t-1 cutoff, t+1 execution',
        treasury_universe='local SH/SZ active issues; >=5 actual-trade quotes in preceding20 sessions; cross-market deduplicated; no scores/labels',
        index='A500 price index, synthetic units; pre-release values are retrospective; no ETF tracking costs or separate dividends',
        gold=GOLD,cash_interest=0,cvar_constraint=False,turnover_cap=None,
        actual_weights='drift with prices, fees and unfilled trades; equal target only',historical_nonblind=True))
    for i in periods:
        date=int(dates[i]);order=None
        if date in schedule:
            source=schedule[date];cutoff=positions[source['cutoff']]
            assert source['cutoff']<source['signal_date']<date and state.date==source['signal_date']
            cols=candidates(bonds,cutoff)
            assert set(cols)==pool[cutoff]
            held={bonds.issues[market.bond_columns[c]]:c for c in state.units if c in market.bond_columns}
            basket=[held.get(bonds.issues[j],bonds.codes[j]) for j in cols]
            assert basket and len(basket)==len(set(basket))
            target={INDEX:.25,GOLD:.25,**{c:.25/len(basket) for c in basket}}
            codes=sorted(set(target)|set(state.units))
            order=freeze_request(state,target,market.marks(cutoff,codes),date,.25,CFG)
            append(output/'decisions.jsonl',dict(signal_date=source['signal_date'],cutoff=source['cutoff'],
                candidate_count=len(basket),bond_codes=basket,target=target,order=asdict(order)))
        holder=SimpleNamespace(market=market,state=state)
        adjusted,flows=JointEnvironment._cashflows(holder,int(i))
        codes=sorted(set(adjusted.units)|(set(order.delta) if order else set()))
        marks,close,buy,sell=market.trading(int(i),codes)
        fill=execute_order(adjusted,order,marks,buy,sell,date,CFG,execution_prices=close)
        previous=state.previous_nav
        state=AccountState(date,{c:u for c,u in fill.state.units.items() if u>0},fill.state.cash,fill.state.previous_nav)
        nav,w=mark_weights(state,marks)
        cats=[w.get(INDEX,0.),math.fsum(v for c,v in w.items() if c not in (INDEX,GOLD)),w.get(GOLD,0.),state.cash/nav]
        append(output/'ledger.jsonl',dict(date=date,nav=nav,cash=state.cash,return_net=nav/previous-1,
            fee=fill.ledger['fees'],categories=cats,units=state.units,markets=marks,
            trades=list(fill.orders),cashflows=flows))
    rows,error=accounting_audit(output/'ledger.jsonl')
    report=summarize(rows)
    for s in [report['full'],*report['annual'].values()]:s['risk_breach_days']=None
    report.update(max_ledger_residual=error,decisions=142,final_nav=rows[-1]['nav'])
    comparison={'equal25':report}
    navs=pd.DataFrame({'date':[prior]+[r['date'] for r in rows], 'equal25':[1.]+[r['nav']/INITIAL for r in rows]})
    for name,folder in ACCOUNTS.items():
        orig=read(folder/'complete.json')
        slim=[]
        for line in (folder/'ledger.jsonl').open(encoding='utf-8'):
            d=json.loads(line)
            slim.append({k:d[k] for k in ('date','nav','return_net','fee','categories','excess')})
        assert [r['date'] for r in slim]==[r['date'] for r in rows]
        np.testing.assert_allclose(np.cumprod([1+r['return_net'] for r in slim])*INITIAL,[r['nav'] for r in slim],rtol=1e-10)
        # Recompute financial metrics from the unchanged saved net returns.
        for r in slim:r.update(gross_turnover=0.,requests=0,unfilled=0)
        recalc=performance(slim)
        for k in ('annual_return','sharpe','cvar95','maximum_drawdown','volatility','cumulative_return'):
            np.testing.assert_allclose(recalc[k],orig['full'][k],atol=1e-10,rtol=1e-10)
        comparison[name]=orig
        navs[name]=[1.]+[r['nav']/INITIAL for r in slim]
    navs.to_csv(output/'normalized-nav.csv',index=False,encoding='utf-8-sig')
    save(output/'comparison.json',comparison)
    steps=[json.loads(s) for s in (output/'decisions.jsonl').open(encoding='utf-8')]
    counts=[d['candidate_count'] for d in steps]
    save(output/'audit.json',dict(status='passed',max_ledger_residual=error,common_dates=True,
        candidate_panel_equivalence=True,min_bonds=min(counts),max_bonds=max(counts),mean_bonds=float(np.mean(counts)),
        unique_bond_codes=len(set(c for d in steps for c in d['bond_codes'])),
        cashflow_events=sum(len(json.loads(s)['cashflows']) for s in (output/'ledger.jsonl').open(encoding='utf-8'))))
    render(output,comparison,navs)
    write_report(output,comparison,counts)
    assert all(digest(Path(p))==h for p,h in before.items())
    verify_files(SOURCE)
    save(output/'complete.json',dict(status='completed_research_unverified',files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps(dict(status='completed',benchmark=report['full'],bond_count=[min(counts),max(counts)]),ensure_ascii=False))


def write_report(output,reports,counts):
    lines=['# 四类各25%基准与三模型10bp比较','',
        '评价区间2024-01-02至2026-09-30，共666个交易日；四组初始规模均为1亿元，每边10bp，现金不计息。三模型直接复核ten-bp-v4完整账本，不重训、不重写既有结果。PPO为28列新选债环境下按10bp重训版本。','',
        '## 基准定义','',
        '股票使用000510.CSI中证A500价格指数点位模拟持有，国债使用本地沪深市场全部合格发行期次等权，黄金使用Au99.99，现金为第四类。每次周度调仓设四类各25%目标，沿用三模型的142次执行日；行情、候选和数量计算截止信号日前一日，在下一共同交易日执行。调仓间持仓数量保持，价格、费用和未成交会使实际比例偏离25%。','',
        f'国债不经过因子打分或前20%筛选，仍保留共同的可交易性条件：上市且未到期/摘牌、过去20个观察日至少5日有成交全价，同一期国债跨市场去重；已有持仓保留原代码，避免重复持有同一期。每次目标国债数{min(counts)}—{max(counts)}，平均{np.mean(counts):.2f}。因此“全部”指本地沪深合格国债，并非全国所有存续国债。','',
        '沿用现有成交全价买卖、估值全价逐日记账、合同票息与到期本金处理。缺少当日成交价则记录未成交，保留持仓；估值缺行只使用截至当日最近有效值，不用未来价格。基准不施加CVaR优化或50%换手上限，以保持固定配置定义；三模型原约束不变。','',
        'A500是价格指数代理，无法直接成交；10bp是对指数模拟份额变化计收的研究费用，未加入ETF跟踪误差，也未另计股票分红。指数发布前历史属于事后回溯值，本次只用于被动基准，不重新进入选股或PPO训练。不同资产池和股票暴露下的差异，不能单独归因于PPO算法。','',
        '## 全期指标','',
        '|方法|累计收益|年化收益|年化波动|夏普|日CVaR95|最大回撤|Calmar|月胜率|费用/万元|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in LABELS.items():
        v=reports[k]['full']
        lines.append(f"|{label}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['volatility']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|{v['calmar']:.4f}|{v['monthly_win_rate']:.2%}|{v['fees']/1e4:.2f}|")
    lines+=['','年化按252日；夏普沿用零无风险利率、日收益均值年化除以样本年化波动；日CVaR95为最差5%日损失的分数尾部均值，数值越小表示实现尾损越低；最大回撤列显示损失幅度。','', '## 平均实际仓位与换手','',
        '|方法|股票|国债|黄金|现金|年化双边总换手|','|---|---:|---:|---:|---:|---:|']
    for k,label in LABELS.items():
        v=reports[k]['full'];s,b,g,c=v['average_categories']
        lines.append(f"|{label}|{s:.2%}|{b:.2%}|{g:.2%}|{c:.2%}|{v['annual_gross_turnover']:.2f}倍|")
    for year in ('2024','2025','2026'):
        lines+=['',f'## {year}'+('（截至9月30日）' if year=='2026' else ''),'',
            '|方法|区间收益|年化收益|年化波动|夏普|日CVaR95|最大回撤|','|---|---:|---:|---:|---:|---:|---:|']
        for k,label in LABELS.items():
            v=reports[k]['annual'][year]
            lines.append(f"|{label}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['volatility']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|")
    lines+=['','## 核验与文件','',
        '逐笔独立重建现金、数量、费用和净值；候选集与原国债建模全候选快照逐期相等，未按有效未来标签过滤；三模型收益指标从原账本重新计算一致。原数据和原模型产物SHA不变。','',
        f'运行目录：`{output.relative_to(ROOT).as_posix()}`。净值数据normalized-nav.csv；逐日账本ledger.jsonl；逐次目标decisions.jsonl；全精度comparison.json。净值与回撤图导出PNG、PDF和SVG，未平滑、未改变收益。', '',
        f'![净值与回撤对比](../{output.relative_to(ROOT).as_posix()}/净值与回撤对比.png)']
    (ROOT/'docs/四类等权A500全候选国债基准对比.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(ROOT/'docs/experiment-results/equal25-a500-all-treasuries.json',dict(run=str(output),reports=reports))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.output.resolve())
