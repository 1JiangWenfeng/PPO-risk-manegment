"""Prepare editorial v1.3 from frozen v1.2 evidence; never train or replay."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVIDENCE = REPO / 'artifacts/report-draft-v12/report-evidence.json'
data = json.loads(EVIDENCE.read_text(encoding='utf-8'))
keys = ['full_q5', 'hmm_cvar', 'ppo_cvar']
names = ['满仓股票', 'HMM-CVaR', 'PPO-CVaR']
prefix = ['Full', 'Hmm', 'Ppo']
accounts = data['accounts']
assert data['common_dates'] and data['common_reference_budgets']
assert data['protocol']['hmm_preference_states'] == 5
assert data['protocol']['common_risk_reference_states'] == 3
assert data['account_paths']['ppo_cvar'].endswith('treasury-reference-wide-resume-v1/ppo_cvar')

def pct(value, places=2):
    return f'{value*100:.{places}f}' + r'\%'

macros = []
for key, pre in zip(keys, prefix):
    a = accounts[key]['full']
    for field, name, fn in [
        ('annual_return', 'Annual', pct), ('cumulative_return', 'Cumulative', pct),
        ('volatility', 'Volatility', pct), ('cvar95', 'Cvar', lambda v:pct(v,4)),
        ('maximum_drawdown', 'Drawdown', pct), ('sharpe', 'Sharpe', lambda v:f'{v:.4f}'),
        ('calmar', 'Calmar', lambda v:f'{v:.4f}')]:
        macros.append('\\newcommand{\\' + pre + name + '}{' + fn(a[field]) + '}')
    macros.append('\\newcommand{\\'+pre+'Stock}{'+pct(a['average_categories'][0])+'}')
    macros.append('\\newcommand{\\'+pre+'Scenario}{'+pct(accounts[key]['daily_scenario_cvar_mean'])+'}')
for key, pre in zip(keys[:2],prefix[:2]):
    reduction=1-accounts['ppo_cvar']['full']['cvar95']/accounts[key]['full']['cvar95']
    macros.append(r'\newcommand{\Ppo'+pre+'CvarReduction}{'+pct(reduction)+'}')
(HERE/'metrics.tex').write_text('\n'.join(macros)+'\n',encoding='utf-8')

def table(filename, caption, label, spec, header, rows, note=''):
    text = r'\begin{table}[htbp]\centering\small'+'\n'
    text += r'\caption{'+caption+r'}\label{'+label+'}\n'
    text += r'\begin{tabular}{'+spec+r'}\toprule'+'\n'
    text += ' & '.join(header)+r'\\\midrule'+'\n'
    text += '\n'.join(' & '.join(row)+r'\\' for row in rows)+'\n'
    text += r'\bottomrule\end{tabular}'+'\n'
    if note: text += r'\note{'+note+'}\n'
    text += r'\end{table}'+'\n'
    (HERE/filename).write_text(text,encoding='utf-8')

full_fields=[('累计收益','cumulative_return',pct),('年化收益','annual_return',pct),
 ('年化波动','volatility',pct),('夏普比率','sharpe',lambda v:f'{v:.4f}'),
 ('实现日CVaR95','cvar95',lambda v:pct(v,4)),('最大回撤幅度','maximum_drawdown',pct),
 ('Calmar比率','calmar',lambda v:f'{v:.4f}'),('月胜率','monthly_win_rate',pct),
 ('年化半双边换手','annual_half_turnover',lambda v:f'{v:.2f}倍')]
table('table-full.tex','2024年1月至2026年9月的全期收益与风险','tab:full','lrrr',
 ['指标']+names,[[label]+[fn(accounts[k]['full'][field]) for k in keys] for label,field,fn in full_fields],
 'CVaR及最大回撤以损失幅度的正值表示；收益已扣除每边5bp费用。三组均为666个共同交易日。')

rows=[]
for label,field in [('年化波动下降','volatility'),('实现日CVaR95下降','cvar95'),('最大回撤幅度下降','maximum_drawdown')]:
    rows.append([label]+[pct(1-accounts['ppo_cvar']['full'][field]/accounts[k]['full'][field]) for k in keys[:2]])
rows.append(['夏普比率提高']+[f"{accounts['ppo_cvar']['full']['sharpe']-accounts[k]['full']['sharpe']:.4f}" for k in keys[:2]])
table('table-reduction.tex','PPO-CVaR相对两组参照的风险变化','tab:reduction','lrr',
 ['指标','相对满仓股票','相对HMM-CVaR'],rows,'由全精度指标计算；比较对象为完整配置方案。')

rows=[]
for year in ['2024','2025','2026']:
    for key,name in zip(keys,names):
        a=accounts[key]['annual'][year]
        rows.append([year+('*' if year=='2026' else ''),name,pct(a['cumulative_return']),
                     f"{a['sharpe']:.4f}",pct(a['cvar95'],4),pct(a['maximum_drawdown'])])
table('table-annual.tex','分年累计收益与风险表现','tab:annual','llrrrr',
 ['期间','方法','累计收益','夏普','日CVaR95','回撤幅度'],rows,
 '2026*为截至9月的不完整年度。分年回撤以该段净值峰值计算，实际组合跨年连续。')
table('table-weights.tex','日终实际持仓的时间平均值','tab:weights','lrrrr',
 ['方法','股票','国债','黄金','现金'],[[n]+[pct(v) for v in accounts[k]['full']['average_categories']] for k,n in zip(keys,names)])
table('table-risk.tex','超过共同情景风险参照的次数','tab:risk','lrrr',
 ['方法','目标（142次）','交易后（142次）','日终（666日）'],
 [[n,str(accounts[k]['target_breaches']),str(accounts[k]['execution_breaches']),str(accounts[k]['full']['risk_breach_days'])] for k,n in zip(keys,names)],
 '满仓股票不施加CVaR约束，其次数仅作共同参照诊断。统计采用原研究的数值判定容差。')

figs=HERE/'figures';figs.mkdir(exist_ok=True)
hashes={}
for name in ['nav_drawdown','annual','tail_risk_return','monthly','weights','daily_cvar']:
    src=EVIDENCE.parent/'figures'/f'{name}.pdf'
    shutil.copy2(src,figs/src.name)
    hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
manifest={'evidence':str(EVIDENCE.relative_to(REPO)),
          'evidence_sha256':hashlib.sha256(EVIDENCE.read_bytes()).hexdigest(),
          'account_paths':data['account_paths'],'copied_figure_sha256':hashes,
          'model_baseline':'v1.2','new_training':False,'new_backtest':False}
(HERE/'sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Prepared 6 tables, metric macros, and 7 frozen figures.')
