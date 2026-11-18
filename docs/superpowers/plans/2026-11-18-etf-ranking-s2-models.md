# ETF S2 三模型、年度前向与候选 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在年度切分上训练三损失模型，输出可追溯日评分和原始/缓冲Q5。

**Architecture:** S1的原始因子/成熟标签→逐版本处理器→三模型各自早停→全年固定预测→候选状态机。拟合入口与最终评分入口物理分离，最终评分不接受训练数据或训练函数。

**Tech Stack:** 现有LightGBM、NumPy、Polars、SciPy、pytest；依赖及约束见[总计划](2026-11-18-etf-ranking-implementation.md)。

## Global Constraints

- 前置[S1](2026-11-18-etf-ranking-s1-data.md)公共异常、协议、因子及年度切分。真实拟合还需训练数据准入和相关决定记录。
- 三臂同样本、同日期，损失不同；年内处理器/参数冻结，真实单种子开发9拟合＋最终3拟合。合成模型验收的较小参数只能标记synthetic，禁止进入真实配置。
- 本计划不新增集成、EMA、PPO或CVaR优化器；候选与持仓分开。

### T07：Huber/MSE/LambdaRank与唯一Rank IC早停

**Files:** 新建src/cvar_portfolio/etf/models.py、ranking.py；tests/unit/etf/test_models.py、test_ranking.py。

**Interfaces:** huber_delta(y:np.ndarray)->float；huber_loss(residual:np.ndarray,delta:float)->np.ndarray；relevance5(y:np.ndarray)->np.ndarray；day_weights(dates:np.ndarray)->np.ndarray；mean_rank_ic(pred:np.ndarray,y:np.ndarray,dates:np.ndarray)->tuple[float,dict]；fit_model(train:pl.DataFrame,valid:pl.DataFrame,feature_names:tuple[str,...],objective:str,params:dict,delta:float|None)->lightgbm.Booster；predict_model(booster:lightgbm.Booster,X:np.ndarray)->np.ndarray。

train/valid必须已由处理器变换，含feature_names的48输入、signal_date、ts_code、连续return_5d，按日期/代码排序。只允许objective=huber/mse/lambdarank；模型输出metadata至少含目标、参数、best_iteration、输入列序与版本。

- [ ] 写损失手算测试，不能仅验证返回长度：

```python
import numpy as np
from cvar_portfolio.etf.models import huber_delta, huber_loss

def test_huber_absolute_return_scale():
    assert huber_delta(np.zeros(20)) == .0001
    loss = huber_loss(np.array([.005,.02,-.02]), .01)
    assert np.allclose(loss, [.0000125,.00015,.00015])
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_models.py tests/unit/etf/test_ranking.py -q`，确认模块缺失失败后实现：

```python
mad = np.median(np.abs(y-np.median(y)))
delta = max(.0001, 1.345*1.4826*mad)
abs_r = np.abs(residual)
loss = np.where(abs_r <= delta, .5*residual**2,
                delta*(abs_r-.5*delta))
```

Huber native参数alpha必须通过当前4.7.0运行行为测试再使用，测试需保存受控合成输入、导出树叶值和预期截断残差更新对照，覆盖delta内外残差；仅get_params显示alpha不足以证明语义。不能证明时该臂失败，不换目标继续。MSE使用regression；LambdaRank使用整数relevance5、group、label_gain=[0,1,2,3,4]。相关性等级用scipy.stats.rankdata(method='average')后min(4,floor(5*(rank−1)/N))；全标签同值组按共同日期过滤。日权重M/(D×N_d)均值1，LambdaRank库内归一化另记。

唯一早停回调模式（所有三臂通用）如下；continuous_y/valid_dates来自valid表，不用排序等级替代相关性标签：

```python
import lightgbm as lgb

def feval(pred, dataset):
    value, diag = mean_rank_ic(pred, continuous_y, valid_dates)
    return 'day_rank_ic', value, True

train_set = lgb.Dataset(X_train, label=train_target, weight=train_weight,
                        group=train_group, feature_name=list(feature_names))
valid_set = lgb.Dataset(X_valid, label=valid_target, reference=train_set,
                        group=valid_group, feature_name=list(feature_names))
booster = lgb.train(dict(params, metric='None'), train_set,
                    num_boost_round=500, valid_sets=[valid_set],
                    feval=feval,
                    callbacks=[lgb.early_stopping(50, first_metric_only=True,
                                                  min_delta=0., verbose=False)])
```

代码中的X_train/X_valid由train/valid按feature_names选列转NumPy；continuous_y/valid_dates由valid.return_5d/signal_date取出；train_weight由day_weights生成。回归train_target/valid_target为连续收益，排序则逐query调用relevance5；group为日期排序后的各组行数。回归train_group/valid_group可为None；排序必须是每日期行数，和总样本数精确相等。params在fit_model中分别映射objective及Huber alpha，不让调用者混入另一目标。真实500/50来自配置，上例是确认值；测试仅以独立synthetic配置降低轮数，不改变生产值。mean_rank_ic对固定可评价日期等权，预测常量贡献0并记录，报告标准IC另标undefined；真实标签常量组在所有模型前统一过滤。

predict_model显式num_iteration=best_iteration，若best_iteration缺失且正常完成最大轮数则取current_iteration并登记；未成功拟合不得回退随机分数。

- [ ] 增加三目标合成可分组学习、同分标签、恒定预测固定分母、早停只有一个指标、同值最佳轮更早、保存model.txt再载入预测一致及处理器/标签不接触valid统计测试。运行上述测试通过后精确提交 `feat: add ETF loss controls and daily Rank IC stopping`。

### T08：年度模型生命周期与最终冻结

**Files:** 新建etf/walkforward.py、tests/unit/etf/test_walkforward.py、tests/integration/test_etf_annual_training.py。

**Interfaces:** version_for_date(day:date,versions:list[dict])->dict；fit_annual(version:dict,features:pl.DataFrame,labels:pl.DataFrame,config:dict,evidence:dict,out:Path)->dict；score_frozen(registry:dict,features:pl.DataFrame,out:Path)->pl.DataFrame。

fit_annual产出registry：version_year、cutoff、score_start/end、kind、模型路径与各自best_iteration、processor_path/hash、delta、48输入顺序、拟合/早停键哈希、max_label_exit、各source_hash及真实运行时间。features原值、labels在内部仅按成熟键join；预测导出不带标签。score_frozen只读取已保存registry/processor/model，API不接受labels、fit回调或参数搜索。

- [ ] 写年度路由测试：

```python
from datetime import date
from cvar_portfolio.etf.walkforward import version_for_date

def test_final_years_share_frozen_model():
    versions = [dict(version_year=2023, kind='final_frozen',
                     score_start=date(2024,1,1), score_end=date(2026,9,30))]
    for day in [date(2024,2,1),date(2025,7,1),date(2026,9,30)]:
        assert version_for_date(day, versions)['version_year'] == 2023
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_walkforward.py tests/integration/test_etf_annual_training.py -q`。
- [ ] 实现严格路由与时点防护：

```python
matches = [v for v in versions if v['score_start'] <= day <= v['score_end']]
if len(matches) != 1:
    raise InvalidData('no unique effective model version')
version = matches[0]
```

fit_annual只接受S1四版本之一，拒绝cutoff年份≥2024或任何已实现标签exit≥cutoff。所有三模型使用相同split键及processor；先在临时产物目录完成三臂，验收后原子发布registry，任何一臂失败保留失败现场而不发布不完整版本。年度更新不能重置下游候选/资金。

资源监控采用子进程训练、父进程psutil统计进程树RSS/墙钟，超过批准限制terminate并记录，不能捕获所有异常后继续当成功。只在执行真实拟合前检查相关决定记录；合成测试不访问本地CSV。fit_annual内部调用T05、T06、T07，训练时验证未传入最终标签，所有输入指纹入registry。

- [ ] 用monkeypatch将fit_model替为直接抛AssertionError，再调用已有合成registry的score_frozen验证未触发拟合；检查2024/2025/2026同一模型hash。记录三开发截止产生9任务、最终3任务，无月度任务；保存载入、失败不发布、超时停止、恢复不重复拟合通过后精确提交 `feat: enforce annual ETF training and frozen final scoring`。

### T09：原始Q5与30%退出带缓冲

**Files:** 新建etf/candidates.py、tests/unit/etf/test_candidates.py。

**Interfaces:** common_pool(features:pl.DataFrame,universe:pl.DataFrame)->pl.DataFrame；select_candidates(scores:list[tuple[str,float]],previous:tuple[str,...],rule:str,min_pool:int)->dict。dict返回selected(tuple)、valid(bool)、reason(str)、K/H、ranked、state_updated。外层持久化previous_state_date、state_age、model_id与评价段；ret_20来自原值而非填补值。

- [ ] 测保留带优先，不误用前次原始Q5或实际持仓：

```python
from cvar_portfolio.etf.candidates import select_candidates

def test_buffer_retains_rank_three_before_new_rank_two():
    scores = [(f'E{i:02}', 10.-i) for i in range(10)]
    out = select_candidates(scores, ('E02',), 'buffered', min_pool=10)
    assert out['valid']
    assert set(out['selected']) == {'E00','E02'}
    assert out['K'] == 2 and out['H'] == 3
```

- [ ] 运行 `D:/python/python.exe -m pytest tests/unit/etf/test_candidates.py -q`。
- [ ] common_pool依次应用U→有效数≥22的S→原始ret_20有效的C；保留所有资格审计，不能以未来收益过滤。候选选择核心：

```python
from math import ceil
ranked = [code for code, score in sorted(scores, key=lambda x:(-x[1],x[0]))]
k, h = ceil(.2*len(ranked)), ceil(.3*len(ranked))
keep = [code for code in ranked[:h] if code in previous][:k]
selected = keep + [code for code in ranked if code not in keep][:k-len(keep)]
```

raw规则直接ranked[:k]；buffered只在有效日推进，pool不足/常量/任意缺失评分返回valid=false、state_updated=false，持久化旧状态并增加年龄，不将旧名单当今日可执行。初始有效状态用raw；不同模型独立、5bp/10bp账户共用相同候选但不共用资金。

- [ ] 补N=11→K3/H4、同分代码稳定、旧成员超K、旧成员失格、无调仓日也递推、缺信号状态恢复和跨年保留状态测试。通过后精确提交 `feat: add isolated daily ETF candidate states`。

## S2退出条件

完成三损失合成行为、年度/最终模型时间边界、持久化恢复与候选状态验收；真实训练必须独立记录准入与实际任务数。下一阶段读取[S3](2026-11-18-etf-ranking-s3-evaluation.md)。
