"""Create report figures/tables from frozen accounts; no training or new backtest."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'docs/reports/multiasset-risk-draft-v1'
FIG = OUT/'figures'
FIG.mkdir(parents=True, exist_ok=True)
SRC = ROOT/'artifacts/joint-ppo/treasury-reference-v3'
SUMMARY = ROOT/'artifacts/joint-ppo/treasury-reference-v3-summary/comparison.json'
report = json.loads(SUMMARY.read_text(encoding='utf-8'))
assert report['ppo_retrained']
assert report['protocol']['risk_budget'] == 'HMM_equity_original_stock_Q5_plus_fresh_equal_weight_treasury_Q5'
labels = {'full_q5':'满仓股票基准', 'hmm_cvar':'HMM-CVaR', 'ppo_cvar':'PPO-CVaR'}
data={}
fingerprints={}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for n,h in json.loads((SRC/'complete.json').read_text())['files'].items():
    assert sha(SRC/n)==h,n
fingerprints[str(SUMMARY.relative_to(ROOT))]=sha(SUMMARY)
assert report['source_sha256'] == sha(SRC/'complete.json')
for n,h in json.loads((SUMMARY.parent/'complete.json').read_text())['files'].items():
    assert sha(SUMMARY.parent/n)==h,n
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
from report_figure_style import render
render(data, report, FIG)

def table(name,heads,rows):
    lines=[r'\begin{center}\small',r'\renewcommand{\arraystretch}{1.35}',r'\begin{tabular}{'+'l'+'r'*(len(heads)-1)+'}',r'\toprule',' & '.join(r'\textbf{'+h+'}' for h in heads)+r' \\ \midrule']
    for i,r in enumerate(rows):
        if name=='annual_table' and i in (3,6): lines.append(r'\midrule')
        lines.append(' & '.join(map(str,r))+r' \\')
    lines += [r'\bottomrule\end{tabular}\end{center}']
    (OUT/(name+'.tex')).write_text('\n'.join(lines),encoding='utf-8')
pct=lambda x:f'{100*x:.2f}\\%'
table('main_table',['方法','年化收益','年化波动率','夏普','日CVaR95','最大回撤'],[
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
first_decisions={}
with (SRC/'ppo_cvar/decisions.jsonl').open(encoding='utf-8') as f:
    for line in f:
        decision=json.loads(line)
        year=decision['order']['execution_date']//10000
        first_decisions.setdefault(year,decision)
for y in [2024,2025,2026]:
    p=SRC/f'policy-{y}/complete.json'
    d=json.loads(p.read_text())
    first=first_decisions[y]
    execution=first['order']['execution_date']
    assert d['last_training_date']==first['cutoff']<d['first_signal']==first['signal_date']<execution
    first_return=int(data['ppo_cvar'].loc[data['ppo_cvar'].date//10000==y,'date'].iloc[0])
    train.append([y,d['last_training_date'],first['cutoff'],d['first_signal'],execution,first_return])
    assert d['risk_reference']=='treasury_q5'
    assert d['checkpoint_sha256']==sha(p.parent/'checkpoint-20.pt')
    fingerprints[str(p.relative_to(ROOT))]=sha(p)
table('train_table',['年度','训练截止','首信号截数','首信号日','首执行日','年内首收益日'],train)
accounts=report['accounts']
ppo=accounts['ppo_cvar']['full']
improvements=[]
for key,label in [('volatility','年化波动下降'),('cvar95','日CVaR95下降'),('maximum_drawdown','最大回撤幅度下降')]:
    improvements.append([label]+[pct(1-ppo[key]/accounts[k]['full'][key]) for k in ('full_q5','hmm_cvar')])
improvements.append(['夏普比率提高']+[f"{ppo['sharpe']-accounts[k]['full']['sharpe']:.4f}" for k in ('full_q5','hmm_cvar')])
table('improvement_table',['指标','相对满仓股票基准','相对HMM-CVaR'],improvements)
derived={'source':str(SUMMARY.relative_to(ROOT)), 'source_sha256':sha(SUMMARY),
         'risk_reduction_formula':'1 - PPO/reference','sharpe_change_formula':'PPO - reference',
         'values':{k:{field:accounts[k]['full'][field] for field in ('volatility','cvar95','maximum_drawdown','sharpe','calmar','monthly_win_rate')} for k in labels},
         'risk_reference':'treasury_q5','source_ppo_retrained':True,'new_training':False,'new_backtest':False}
(OUT/'derived_metrics.json').write_text(json.dumps(derived,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'figure_sources.json').write_text(json.dumps({'description':'Direct treasury Q5 reference: audited frozen ledgers and freshly trained annual policies; rendering only','source_sha256':fingerprints,'style':'academic-v0.9-vector','figures':[p.name for p in sorted(FIG.glob('*.pdf'))]},ensure_ascii=False,indent=2),encoding='utf-8')
print('Generated',len(list(FIG.glob('*.png'))),'figures and 7 tables')
