"""发布原HMM+CVaR两项修改的同区间比较；不运行策略。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay_q5_original_two_changes import OUTPUT, CACHE, read, dump, sha, bind


def main():
    assert not (OUTPUT/'publish.done.json').exists()
    audit = read(OUTPUT/'audit.done.json')
    assert audit['passed'] and sha(OUTPUT/'comparison.json') == audit['comparison_sha256']
    generation = read(OUTPUT/'generate.done.json')
    for name, expected in generation['files'].items():
        assert sha(OUTPUT/name) == expected, name
    assert bind() == read(OUTPUT/'sources.json')
    result = read(OUTPUT/'comparison.json')
    old, new = [result['groups'][k] for k in ('control-original', 'changed-stock5-etf511010')]
    schema = read(CACHE/'inputs/schema.json')
    dates = np.asarray(schema['dates'])
    states = pd.read_parquet(CACHE/'inputs/states.parquet').set_index('date')
    probs = states.reindex(dates)[['p_low', 'p_normal', 'p_stress']].to_numpy(float)
    max_probability_error, earliest = 0., 99999999
    for i in range(142):
        with np.load(OUTPUT/f'control-original/certificates/{i:03}.npz') as c0, np.load(
                OUTPUT/f'changed-stock5-etf511010/certificates/{i:03}.npz') as c1:
            np.testing.assert_array_equal(c0['q5'], c1['q5'])
            np.testing.assert_array_equal(c0['probabilities'], c1['probabilities'])
            row = int(c1['row'])
            history, current, uniform = probs[row-252:row], probs[row], 1/252
            conditional = ((history+uniform)/(history.sum(axis=0)+1))@current
            deviation, blend = conditional-uniform, .5
            if deviation.max() > 0:
                blend = min(blend, 3*uniform/deviation.max())
            error = float(np.max(np.abs(c1['probabilities']-(uniform+blend*deviation))))
            max_probability_error = max(error, max_probability_error)
            earliest = min(earliest, int(dates[row-252]))
    assert max_probability_error < 1e-14
    dump(OUTPUT/'additional_audit.json', dict(passed=True, q5_identical=True,
        conditional_probabilities_identical=True, independently_rebuilt_probability_max_error=max_probability_error,
        earliest_scenario_start=earliest, issuer_return_events_verified=False))
    rows = []
    for label, key, percentage in [
        ('累计净收益', 'cumulative_return', True), ('年化净收益', 'cagr', True),
        ('年化波动率', 'volatility', True), ('夏普', 'sharpe', False),
        ('实现日CVaR95', 'cvar95', True), ('最大回撤', 'max_drawdown', True),
        ('最差单日', 'worst_day', True), ('Calmar', 'calmar', False),
        ('月胜率', 'monthly_win_rate', True), ('年化半双边换手', 'annualized_half_gross_turnover', False),
        ('总费用（元）', 'fees_rmb', False), ('股票费用（元）', 'stock_fees', False),
        ('国债费用（元）', 'bond_fees', False), ('期末净值（元）', 'final_nav', False),
        ('平均股票仓位', 'actual_stock', True), ('平均国债仓位', 'actual_bond', True),
        ('平均现金仓位', 'actual_cash', True)]:
        scale = 100 if percentage else 1
        rows.append(dict(指标=label, 原HMM_CVaR=old[key]*scale, 修改后=new[key]*scale,
                         变化=(new[key]-old[key])*scale, 单位='百分比；变化为百分点' if percentage else '原单位'))
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT/'comparison_table.csv', index=False, encoding='utf-8-sig')
    lines = ['# 原HMM＋CVaR：股票5bp与511010国债ETF替换实验', '',
        '2026-11-23；2024-01-02至2026-09-30，666日，初始100万元。历史非盲、数据未认证；无alpha重训或模型晋升。', '',
        '## 结论', '',
        f'仅改变股票每边10bp→5bp、国债CBA00621→511010.SH后，年化净收益{old["cagr"]:.4%}→{new["cagr"]:.4%}，'
        f'夏普{old["sharpe"]:.6f}→{new["sharpe"]:.6f}，实现日CVaR95 {old["cvar95"]:.6%}→{new["cvar95"]:.6%}。',
        f'总费用减少{old["fees_rmb"]-new["fees_rmb"]:,.2f}元，期末净值增加{new["final_nav"]-old["final_nav"]:,.2f}元。'
        '两版HMM计划股票仓位逐次完全相同，实际平均股票仓位均约76.25%，不是偏债88%的四类逆波动简版。', '',
        '## 方法保持与两项变更', '',
        '- 原LightGBM/XGBoost/MLP权重、91因子、0.375/0.375/0.25融合、原EMA15评价日期序列与Q5缓冲保持。',
        '- HMM目标股票仓位、252日起点对齐条件情景、动态Q5股债参照预算、fixed_stock=True、原桶式Clarabel配置、单股与50%换手限制及回退链保持。',
        '- 仅股票交易费用改每边5bp；国债费用保持每边5bp；债券风险情景与估值、买卖价格同步替换为511010.SH研究单位价格。',
        '- 未加入黄金、逆波动配置、HMM上限化或固定2023风险预算。',
        '- 保留原首日执行、次日收盘、冻结研究数量、原买卖阻断及资金缩单规则；国债仍按连续研究单位处理，不额外加入整手、分红事件或新的ETF交易状态过滤。', '',
        '国债ETF价格来自此前绑定的本地511010统一研究序列，沿用归一化研究单位口径，不是已认证的真实份额现金分红账本。'
        'ETF与原短久期国债财富指数并非同一种资产；两项合并变更的效果不能全部归为手续费下降。', '',
        '## 全期指标', '', '|指标|原HMM＋CVaR|修改后|变化|', '|---|---:|---:|---:|']
    for row in rows:
        unit = '%' if row['单位'].startswith('百分比') else ''
        delta_unit = '个百分点' if unit else ''
        lines.append(f'|{row["指标"]}|{row["原HMM_CVaR"]:.6f}{unit}|{row["修改后"]:.6f}{unit}|{row["变化"]:+.6f}{delta_unit}|')
    lines += ['', '夏普：日净收益算术均值/样本标准差×√252，无风险率0；年化净收益采用几何复利。'
              'CVaR为最差5%概率质量的平均日损失，换手为实际买卖额之和的一半/前日净值，再按252/666年化。', '',
              '## 分年收益', '', '|年份|原HMM＋CVaR|修改后|变化（百分点）|', '|---|---:|---:|---:|']
    for year, value in old['yearly_returns'].items():
        observed = new['yearly_returns'][year]
        lines.append(f'|{year}{"年1—9月" if year=="2026" else "年"}|{value:.4%}|{observed:.4%}|{100*(observed-value):+.4f}|')
    lines += ['', '2026年仅1—9月，未年化。两版月胜率均23/33。', '', '## 求解与成交后风险', '',
              '|项目|原HMM＋CVaR|修改后|', '|---|---:|---:|']
    risks = [result['risk_audit'][k] for k in ('control-original', 'changed-stock5-etf511010')]
    for label, key in [('调仓次数','rebalances'), ('目标CVaR超限','target_exceedances'),
                       ('成交后CVaR超限','executed_exceedances')]:
        lines.append(f'|{label}|{risks[0][key]}|{risks[1][key]}|')
    lines += [f'|最大成交后超预算（bp）|{risks[0]["max_executed_excess"]*10000:.6f}|{risks[1]["max_executed_excess"]*10000:.6f}|',
              '', '两版均141次优化Solved、无回退，首次按参照建仓。目标可行不代表实际成交后的风险仍在限额内；'
              '76/142次成交后超限仍存在，不能宣称此次修复了风险约束执行问题。', '',
              '## 核验与来源', '',
              '1. 先用缓存的三模型原始预测重新融合，只取原评价日期前一日，重建原EMA与Q5；没有使用新版risk-mask后的Q5。',
              '2. 在原10bp与CBA00621下复跑控制组，两账户全部666日列及142次风险记录与原冻结结果按既定浮点容差匹配。',
              '3. 然后调用同一原包replay与allocator、execution实现，只替换配置中的股票费率和国债价格序列；外部包不修改。',
              '4. 生成退出后，独立进程核验逐日净值、现金、损益与费率恒等式，从原收益重建缺失代理情景，独立尾部积分计算动态预算、目标与实际CVaR。',
              f'5. 另从绑定HMM历史独立重算条件概率，最大差{max_probability_error:.3g}；两版每次Q5与情景概率逐项相同。',
              '', f'缓存来源root manifest SHA：{read(OUTPUT/"protocol.json")["source_cache_manifest"]}。'
              '直接消费缓存、原股票数据、冻结包、原结果及脚本均有运行前后SHA核对。',
              '', f'生成阶段耗时{generation["elapsed_seconds"]:.2f}秒，峰值工作集{generation["peak_working_set_bytes"]/2**20:.2f}MiB；'
              '不重算4.49GB因子缓存，也不重训alpha。资源仅指本次生成进程。', '',
              '产物：comparison.json、comparison_table.csv、control_equivalence.json、audit.done.json、additional_audit.json、'
              '两组daily CSV/risk_weekly.csv、每次调仓的无损压缩权重证据及publish.done.json。'
              '本轮不重复旧全仓测试；新增尾部积分2项手算校验及真实完整路径一致性、独立财务风险核验通过。', '',
              '只完成既有历史非盲区间的两项合并变更实验，未拆分成本与ETF替换各自的独立效应，也未解决原始数据认证缺口。', '',
              '![净值与回撤](nav-drawdown.png)']
    with (OUTPUT/'report.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for case, label in [('control-original', 'Original: 10bp + CBA00621'),
                        ('changed-stock5-etf511010', 'Changed: 5bp + 511010')]:
        frame = pd.read_csv(OUTPUT/case/'hmm_conditional_cvar_daily.csv')
        x = pd.to_datetime(frame.return_dates.astype(str), format='%Y%m%d')
        nav = frame.nav_amount.to_numpy()/1e6
        axes[0].plot(x, nav, label=label)
        axes[1].plot(x, nav/np.maximum.accumulate(np.r_[1., nav])[1:]-1, label=label)
    axes[0].set_ylabel('Net asset value / initial')
    axes[1].set_ylabel('Drawdown')
    for ax in axes:
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUTPUT/'nav-drawdown.png', dpi=150); plt.close(fig)
    assert bind() == read(OUTPUT/'sources.json')
    dump(OUTPUT/'publish.done.json', dict(completed=True, script_sha256=sha(Path(__file__)),
        files={str(p.relative_to(OUTPUT)):sha(p) for p in OUTPUT.rglob('*') if p.is_file()},
        nonblind=True, data_certified=False, alpha_retrained=False))
    print('publish: passed')


if __name__ == '__main__':
    main()
