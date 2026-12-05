"""Generate the Chinese experiment note from sealed five-state results."""
from pathlib import Path
from run_hmm_cvar_stock_mapping import REPO, read, verify_files


def report(source):
    verified = verify_files(source)
    result = read(source/'comparison.json')
    fitting = read(source/'filter-audit.json')
    turnover = read(source/'execution-turnover.json')
    names = {'transition_hmm_original': '三状态原映射（100/85/60）',
             'transition_m50_35_20': '三状态低仓位（50/35/20）',
             'five_state': '五状态（100/80/60/40/20）'}
    lines = ['# 五状态 HMM-CVaR 概率加权实验', '',
        '2026-11-27；评价区间2024-01-02—2026-09-30，共666个观察日、142次周度调仓。', '',
        '## 实验设置', '',
        '本轮只新增一组五状态HMM。市场状态从低风险至高风险排序，对应100%、80%、60%、40%、20%的股票偏好锚点。以过滤概率加权生成连续偏好：', '',
        '$$h_t=1.0p_{1,t}+0.8p_{2,t}+0.6p_{3,t}+0.4p_{4,t}+0.2p_{5,t}.$$','',
        '例如五状态概率为10%、20%、30%、25%、15%时，股票偏好为57%。这不是最终股票仓位；原红色预警仍将偏好封顶为75%，随后CVaR与换手约束共同决定目标持仓。', '',
        '模型使用20日市场波动率、60日回撤和5日下跌股票占比三个特征。按月使用此前504—756个有效观察日拟合对角高斯HMM；中位数及四分位距只在训练窗口估计。每次使用固定种子7、19、42初始化，以训练似然选择满足每状态至少5%训练占比的候选，不按回测收益挑选。状态顺序由训练段标准化发射均值确定。', '',
        '初始状态自转移概率保持92%，其余8%平均分配给另外四个状态。最多80次EM迭代，每观察值似然收敛阈值为1e-5，方差下限1e-4。月初拟合不包含当日观察，日内状态更新使用过滤概率，不把平滑概率用于配置。', '',
        f"共完成{fitting['fits']}次月度拟合，无健康候选而沿用旧模型的次数为{fitting['retained_fits']}；产生{fitting['rows']}条逐日概率。保存的模型逐日重放最大概率差为{fitting['maximum_error']:.2g}。", '',
        '股票、国债因子模型及其历史前向得分不重训。保持股票分桶、国债前20%筛选、Au99.99、现金、每边5bp和100万元起始资金。三个对照账户均采用“当期入选债等权＋落选旧债按持仓比例只减不加”，目标半双边换手上限50%，无预算缓冲、不放松换手。', '',
        '本轮五状态只用于配置偏好。共同CVaR预算、历史情景概率、单股上限及红色预警继续使用原三状态风险参照，避免同时更改风险尺度。因而这是五状态配置模型接入冻结风险层的实验，并非将风险引擎中的全部HMM一并改为五状态。', '',
        '## 全期指标', '',
        '| 方案 | 累计收益 | 年化收益 | 年化波动 | 夏普 | 日CVaR95 | 最大回撤幅度 | 平均股票仓位 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, a in result['accounts'].items():
        r = a['full']
        lines.append(f"| {names[name]} | {r['cumulative_return']:.2%} | {r['annual_return']:.2%} | {r['volatility']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} | {r['average_categories'][0]:.2%} |")
    lines += ['', '## 分年指标', '', '2026年为1—9月。账户跨年连续，分年回撤从年初重新计算。', '',
        '| 方案 | 年份 | 区间收益 | 夏普 | 日CVaR95 | 最大回撤幅度 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for name, a in result['accounts'].items():
        for year, r in a['annual'].items():
            lines.append(f"| {names[name]} | {year} | {r['cumulative_return']:.2%} | {r['sharpe']:.4f} | {r['cvar95']:.4%} | {r['maximum_drawdown']:.2%} |")
    a = result['accounts']['five_state']; r = a['full']; d = result['diagnostics']
    lines += ['', '## 仓位、状态和风险约束', '',
        '| 股票 | 国债 | 黄金 | 现金 |', '| ---: | ---: | ---: | ---: |',
        '| '+' | '.join(f'{v:.2%}' for v in r['average_categories'])+' |', '',
        f"平均股票偏好{d['mean_stock_preference']:.2%}，范围{d['min_stock_preference']:.2%}—{d['max_stock_preference']:.2%}；成交后日终股票仓位范围{r['category_min'][0]:.2%}—{r['category_max'][0]:.2%}。", '',
        '| 状态（风险由低到高） | 股票锚点 | 平均概率 | 成为最大概率状态的调仓次数 |',
        '| --- | ---: | ---: | ---: |']
    for i, (p, count) in enumerate(zip(d['mean_probabilities'], d['dominant_state_counts'])):
        lines.append(f'| {i+1} | {1-.2*i:.0%} | {p:.2%} | {count} |')
    lines += ['',
        f"目标CVaR超限{a['target_breaches']}次，成交后超限{a['execution_breaches']}次，日终超限{r['risk_breach_days']}天。最大目标换手{a['max_target_turnover']:.6%}，平均目标换手{a['mean_target_turnover']:.2%}。", '',
        f"实际含现金半双边成交换手最大{turnover['executed_max']:.4%}，超过50%的次数为{turnover['executed_over_50_count']}。该值按成交价格、交易前净值及成交金额独立重算，不能用目标换手代替。全期费用{r['fees']:,.2f}元，年化证券半双边成交换手{r['annual_half_turnover']:.2f}倍。", '',
        '## 结果解释与留存', '',
        '五状态模型增加了市场风险分层，但同时改变了偏好锚点的范围和间距。比较结果包含状态识别、映射及实际暴露的共同影响，不能单独归因为增加两个隐状态。三状态低仓位方案作为上一轮候选参照保留，两者风险暴露并不相等。', '',
        '该历史评价区间已经查看，结果属于历史敏感性研究。保留本轮实验，不自动晋升或替换报告基准。', '',
        f'输入来源、代码快照及{verified}份产物哈希核验通过，逐日现金、数量、费用及风险约束另有独立核验；股票与国债入选集合、评价日期和共同预算与对照一致。4项新单元测试覆盖五状态过滤、概率映射、未来数据扰动隔离及EM拟合；连同4项国债持仓过渡测试共8项通过。', '',
        '- 配置：`configs/hmm-five-state.json`。',
        '- 运行：`scripts/run_hmm_five_state.py`。',
        f'- 结果：`{source.relative_to(REPO).as_posix()}/comparison.json`、`comparison.csv`。',
        '- 状态与模型：`five_states.csv`、`monthly_fits.json`、`mapping-evidence.json`。',
        '- 账户与核验：`mapped/`、`filter-audit.json`、`execution-turnover.json`。']
    path = REPO/'docs/HMM-CVaR五状态概率加权实验.md'
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    report(REPO/'artifacts/joint-ppo/hmm-five-state-v1')
