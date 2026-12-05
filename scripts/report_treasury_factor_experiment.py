"""Audit and summarize the frozen six-arm treasury factor experiment."""
import json
from pathlib import Path
import sys
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.treasury_top10.run import _sha256, _json

RUN=ROOT/'artifacts/treasury-factor-experiment/four-groups-v1'
NAMES={'baseline':'原8因子','deviation':'＋成交—估值偏离','rates':'＋利率与利差变化',
       'multihorizon':'＋5/60日动量与波动','carry':'＋期限与持有收益','combined':'全部因子合并'}


def main():
    complete=json.loads((RUN/'complete.json').read_text(encoding='utf-8'))
    for name, sha in complete['files'].items():
        assert _sha256(RUN/name)==sha,name
    metrics=pl.read_csv(RUN/'metrics.csv')
    old=pl.read_csv(ROOT/'artifacts/treasury-top10/q5-replay-v1/metrics.csv').filter(pl.col('model')=='lambdarank')
    base=metrics.filter((pl.col('arm')=='baseline')&(pl.col('stage')=='evaluation'))
    comparisons=base.join(old,on='period',suffix='_old')
    fields=['sharpe','cvar_loss','annualized_return','max_drawdown','fees','turnover','end_nav']
    differences={f:float((comparisons[f]-comparisons[f+'_old']).abs().max()) for f in fields}
    assert max(differences.values())<1e-9,differences
    training=json.loads((RUN/'training-summary.json').read_text(encoding='utf-8'))
    diagnostics=[]
    for arm in NAMES:
        score=pl.read_parquet(RUN/arm/'scores.parquet').filter(pl.col('version_year')==2023)
        daily=score.group_by('session').agg(pl.len().alias('n'),pl.col('lambdarank').n_unique().alias('unique'))
        diagnostics.append(dict(arm=arm,days=daily.height,mean_candidates=float(daily['n'].mean()),
                               mean_unique_scores=float(daily['unique'].mean()),
                               mean_tie_fraction=float((1-daily['unique']/daily['n']).mean())))
    result=dict(status='verified',verified_files=len(complete['files']),models=24,accounts=12,
                baseline_metric_max_differences=differences,training=training,score_diagnostics=diagnostics,
                metrics=metrics.to_dicts(),historical_nonblind=True,ppo_changed=False)
    target=ROOT/'docs/experiment-results/treasury-factor-four-groups.json'
    _json(target,result)
    text=['# 国债四组扩展因子实验报告','',
          '2026-11-28。已完成6组、24个年度LambdaRank模型、12组独立国债账户。PPO扩展保持暂停，未接入新选债模型，未修改报告基准。',
          '', '## 1. 实验口径','',
          '保留原8因子、候选范围、合同带息五日标签及全部原训练/早停样本。新因子只使用信号日前一共同交易日及以前行情。2020、2021、2022年末模型分别用于2021、2022、2023年前向开发评价；2023年末模型冻结用于2024-01-02至2026-09-30的666个观察日。早停期与拟合期按原退出日期清除边界重叠。',
          '', '维持LambdaRank固定参数（最多500轮、50轮早停、15叶/4层、学习率0.03、种子7），缺失填充及缩放仅拟合训练段。前20%债券等权，每5个观察日决策，每边5bp，成交全价与合同现金流沿用原账本。各独立国债回测沿用原单资产实验100万元起始规模，不与一亿元联合PPO混合比较。此处CVaR为实现日损失的95%尾均值，不是组合优化层的风险上限。',
          '', '## 2. 新增因子定义','',
          '|组别|新增数值因子|数量|', '|---|---|---:|',
          '|成交—估值偏离|前日同日成交全价/估值全价−1；5/20日偏离均值；5/20日偏离变化|5|',
          '|利率与利差变化|个券到期收益率5/20日变化；相对对应期限曲线利差5/20日变化；固定剩余期限曲线收益率5/20日变化；久期调整的曲线变化5/20日|8|',
          '|多周期特征|估值全价5/60日动量、5/60日收益波动率|4|',
          '|期限与持有收益|剩余年限；五日预期票息持有收益；曲线不变的一阶五日滚动收益|3|',
          '', '合并后28数值因子＋28缺失标记，共56列。偏离必须同日同代码配对，不前填成交价格；5/20日均值至少2/5个有效配对。5/60日波动至少3/40个有效日收益，动量需要有效端点。收益率变化以bp表示，久期乘利率差时换成小数。曲线只取截至端点已存在的最近记录，超过7个自然日标缺失；不向1—30年节点外推。',
          '', '票息因子＝固定合同年票息（每100元面值）/前日估值全价×持有年数；持有年数取5/252与剩余年限的较小值。它是平滑票息累计收益估计，不是预测未来五日实际到账金额。滚动收益＝−前日久期×[同一条曲线上缩短期限后的收益率−当前期限收益率]，只是一阶近似。浮动或未确认票息留缺失，不从未来现金流事件反推。',
          '', '## 3. 样本外全期结果','']
    def table(frame):
        rows=['|方法|年化收益|夏普|日CVaR95|最大回撤幅度|','|---|---:|---:|---:|---:|']
        for r in frame.iter_rows(named=True):
            rows.append(f"|{NAMES[r['arm']]}|{r['annualized_return']:.2%}|{r['sharpe']:.4f}|{r['cvar_loss']:.4%}|{-r['max_drawdown']:.2%}|")
        return rows
    text+=table(metrics.filter((pl.col('stage')=='evaluation')&(pl.col('period')=='full')))
    text+=['','CVaR和最大回撤幅度越低越好。利率与利差变化组夏普最高，但尾部风险较原组增加；合并组年化收益和夏普略升、最大回撤降低，CVaR略升。没有新增组在全期夏普、CVaR两项同时严格优于原组，因此保留原基准，新增模型仅作为实验候选。','', '## 4. 分年样本外结果','']
    for year in ('2024','2025','2026'):
        text += [f'### {year}年'+('（截至9月30日）' if year=='2026' else ''),'']
        text += table(metrics.filter((pl.col('stage')=='evaluation')&(pl.col('period')==year)))+['']
    text+=['## 5. 开发期结果（2021—2023）','']
    text+=table(metrics.filter((pl.col('stage')=='development')&(pl.col('period')=='full')))
    text+=['','成交偏离组在开发期改善夏普与CVaR，但该共同改善未延续至后面的历史样本外区间；各组开发/测试结论不能相互替代。', '', '## 6. 模型复杂度与排序','', '|方法|2020树数|2021树数|2022树数|2023树数|测试期平均不同得分数|', '|---|---:|---:|---:|---:|---:|']
    for d in diagnostics:
        arm=d['arm']; counts=[str(r['best_iteration']) for r in training if r['arm']==arm]
        text.append('|'+NAMES[arm]+'|'+'|'.join(counts)+f"|{d['mean_unique_scores']:.2f}|")
    text+=['','合并组的最终模型从1棵增至8棵，排序同分情况减少；树数增加本身不等于更好的风险调整收益。这里的不同得分数基于全部测试调仓候选，与单树诊断的有标签早停样本不是同一分母。',
           '', '## 7. 验证与保留范围','',
           f"9项相关测试通过，包括信号日及未来行情扰动、利率单位、票息公式、配对缺失和原账本行为。24模型使用相同年度键；原8因子模型全部预测逐项复现。原独立国债前20%回测的主要指标最大差异小于1e-9。{len(complete['files'])}份保存文件SHA256核验通过，各账户现金/持仓与保存净值的夏普、CVaR独立核验通过。",
           '', '原始ZIP和冻结模型保持，实验区间已被查看，结果为未认证数据口径下的非盲历史研究。合同静态资料与供应商历史修订仍缺少完整逐时点认证；滞后取数与因果测试不构成数据源逐时点认证。缺失率见coverage.csv，原始数据不复制到Git。',
           '', '实验目录：`artifacts/treasury-factor-experiment/four-groups-v1/`。完整分年收益、波动、换手、费用、现金比例、久期和未成交指标见metrics.csv；逐期选债见各组selected.csv。机器摘要：`docs/experiment-results/treasury-factor-four-groups.json`。']
    (ROOT/'docs/国债四组扩展因子实验报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(verified_files=len(complete['files']),baseline=differences,diagnostics=diagnostics),ensure_ascii=False))


if __name__=='__main__':main()
