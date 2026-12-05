# S3：PPO、有限实验与报告实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从原始动作概率正确训练 PPO，支持可核对恢复与有限矩阵，并输出同数据的有/无风控比较。

**Architecture:** Policy 与风险求解解耦，PPO 保存潜动作而不是投影权重；runner 唯一管理时间切分、权限、资源、检查点和运行清单，evaluation 只读已完成产物。

**Tech Stack:** PyTorch、NumPy、SciPy、pytest；不引入新的 RL 框架依赖。

## Global Constraints

继承[总计划](2026-11-12-ashare-ppo-implementation.md)及 S1/S2 类型和接口。真实训练需要阶段门、数据证据和执行授权，不由本文创建。所有命令是待实现入口，不能作为当前已可运行的操作说明。

## Task 9：原始动作策略与 PPO 更新

**Files:** 新建 `src/cvar_portfolio/rl/policy.py`、`ppo.py`；测试 `tests/unit/rl/test_policy.py`、`test_ppo.py`。

**Interfaces:** `ActorCritic(obs_dim: int, action_dim: int)`；`distribution(obs: torch.Tensor) -> torch.distributions.Independent`；`value(obs) -> torch.Tensor`；`act(obs) -> tuple[Tensor,Tensor,Tensor]` 返回 raw_action/log_prob/value；`gae(transitions: list[Transition], gamma: float, lam: float) -> tuple[np.ndarray,np.ndarray]` 返回 advantages/returns；`update_ppo(model, optimizer, transitions, cfg: dict) -> dict` 返回loss/KL/梯度日志。

- [ ] 写失败测试：相同策略对同一原始动作的概率比为1，不使用执行权重。

```python
import torch
from cvar_portfolio.rl.policy import ActorCritic

def test_ratio_uses_same_latent_action():
    torch.manual_seed(7)
    net = ActorCritic(8, 3)
    obs = torch.zeros((4,8))
    raw, old_lp, value = net.act(obs)
    ratio = torch.exp(net.distribution(obs).log_prob(raw) - old_lp)
    assert torch.allclose(ratio, torch.ones(4))
    assert value.shape == (4,)
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_policy.py tests/unit/rl/test_ppo.py -q`，首轮失败来自缺模块。
- [ ] 实现 actor/critic 各两个128 Tanh，actor输出原始高斯均值，逐动作log_std初始化−1、裁到[-5,1]，`Independent(Normal(mu,std),1)` 负责联合概率。训练采样，评估用均值潜动作；softmax在环境映射中计算。初始化/裁剪为本次实现默认建议，保存于配置；不要使用 dropout 使新旧概率比无意义变化。

```python
mu = self.actor(obs)
std = self.log_std.clamp(-5., 1.).exp().expand_as(mu)
dist = torch.distributions.Independent(torch.distributions.Normal(mu, std), 1)
raw = dist.sample()
old_log_prob = dist.log_prob(raw).detach()
```

每 transition 用真实 next_value，terminal后为0；时间截断 bootstrap下一状态价值但截断GAE递推，不串到新episode。rollout末不是terminal，不重置账户。

```python
carry = 0.
advantages = np.zeros(len(transitions), dtype=np.float64)
for t in range(len(transitions)-1, -1, -1):
    tr = transitions[t]
    boot = 0. if tr.terminated else tr.next_value
    delta = tr.reward + gamma * boot - tr.value
    cont = not (tr.terminated or tr.truncated)
    carry = delta + gamma * lam * cont * carry
    advantages[t] = carry
returns = advantages + np.array([tr.value for tr in transitions])
```

更新前固定old_log_prob、returns和advantages；优势按整个rollout归一化，ε=1e-8；256步、64 batch、10轮，每次更新仅用当前策略采样的rollout，不跨策略重用buffer。loss为下式，Adam lr=3e-4，梯度裁剪0.5；Critic不额外改变奖励尺度。

```python
ratio = torch.exp(new_log_prob - old_log_prob)
surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
loss = -surrogate.mean() + .5 * (value - returns).pow(2).mean()
```

观察KL/clip_fraction/entropy/gradient_norm并记录；不依验证收益提前停止。NaN/Inf梯度或非有限loss立即失败并保存诊断，不调学习率重试直到胜出。每种子同初始权重供三风险臂使用；无监督预训练未包含在首轮，不新增暗含warmstart。
- [ ] 添加手算两步GAE、真终止与时间截断差异、参数更新后有限、相同seed初始化逐位一致测试，运行 `python -m pytest tests/unit/rl/test_policy.py tests/unit/rl/test_ppo.py -q`。
- [ ] 提交建议 `feat: 实现基于原始动作概率的PPO训练`。

## Task 10：可审计检查点与精确恢复

**Files:** 新建 `src/cvar_portfolio/rl/checkpoint.py`；测试 `tests/unit/rl/test_checkpoint.py`、`tests/integration/rl/test_resume.py`。

**Interfaces:** `save_checkpoint(path: Path, payload: dict) -> str` 返回文件SHA；`load_checkpoint(path: Path, expected_protocol: str) -> dict`；`capture_rng() -> dict`；`restore_rng(state: dict) -> None`。使用torch序列化仅加载本工程信任的本地产物，不加载外部下载的任意 pickle。

- [ ] 写失败测试，协议不一致不能续跑。

```python
import pytest
from cvar_portfolio.rl.checkpoint import save_checkpoint, load_checkpoint

def test_reject_resume_under_new_protocol(tmp_path):
    p = tmp_path / 'step.pt'
    save_checkpoint(p, {'protocol_hash':'one','schema_version':'rl-v1'})
    with pytest.raises(ValueError, match='PROTOCOL_MISMATCH'):
        load_checkpoint(p, 'two')
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_checkpoint.py -q`。
- [ ] 实现临时文件＋flush/fsync＋`os.replace` 原子写，保存 SHA 清单；清单存在但哈希不一致时拒绝读取。保存 model、optimizer、Python/NumPy/Torch CPU/CUDA RNG、环境snapshot、preprocessor、预算、资产顺序、step/episode计数、rollout原始动作及old_log_prob、更新epoch/minibatch游标、累计墙钟/失败计数和配置指纹。

```python
tmp = path.with_suffix(path.suffix + '.tmp')
with tmp.open('wb') as fh:
    torch.save(payload, fh)
    fh.flush()
    os.fsync(fh.fileno())
os.replace(tmp, path)
```

每完成一个环境step写推进日志；每rollout采样完成和更新完成写检查点。非原子中断只恢复到最后已提交checkpoint，丢弃其后未提交的尾部日志并保留原日志副本；不得重复累计费用或把未完成更新标为完成。预算停止尽量在完成step/更新后安全退出；底层进程被强停不承诺保存正在执行的半步。
- [ ] 在CPU合成数据上比较连续跑2个rollout与跑1个后恢复1个：参数、优化器、动作、账户和已提交步骤一致；时间戳/耗时不参与逐位一致比较。CUDA需另开确定性选项记录算法，不能仅凭CPU测试宣称GPU逐位恢复。运行 `python -m pytest tests/unit/rl/test_checkpoint.py tests/integration/rl/test_resume.py -q`。
- [ ] 提交建议 `feat: 增加RL原子检查点与恢复审计`。

## Task 11：入口、资源测量和有限实验清单

**Files:** 新建 `src/cvar_portfolio/rl/runner.py`、`scripts/run_rl.py`；测试 `tests/unit/rl/test_runner.py`、`tests/integration/rl/test_matrix.py`。仅在实际有测试后按需增加 pytest markers，不改变既有默认矩阵入口。

**Interfaces:** `build_run_matrix(cfg: dict) -> list[dict]`；`preflight(cfg: dict) -> dict`；`run_phase(cfg: dict, phase: str, run_id: str | None=None) -> dict`。阶段仅允许 `preflight/prepare/smoke/train/evaluate/report`；evaluate另需scope=development/final，final读取授权开关。

- [ ] 写失败测试：矩阵27次主训练，E3不被误列为训练臂，不会因报告启动新训练。

```python
from cvar_portfolio.rl.runner import build_run_matrix

def test_matrix_keeps_e3_out_of_training():
    cfg = {'folds':['fold_1','fold_2','fold_3'], 'seed_list':[7,17,27],
           'arms':['E0','E1','E2'], 'total_steps':25600}
    runs = build_run_matrix(cfg)
    assert len(runs) == 27
    assert all(r['arm'] != 'E3' for r in runs)
    assert sum(r['total_steps'] for r in runs) == 691200
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_runner.py -q`。
- [ ] 实现显式状态机、源/配置哈希和独立输出目录。矩阵生成用固定顺序，已完成相同指纹条目跳过，不覆盖；恢复不能重置累计时间限额。preflight只检查依赖运行、配置、路径和证据存在，不读最终数据，不下载或安装包。

```python
from itertools import product
def build_run_matrix(cfg):
    return [dict(fold=f, seed=s, arm=a, total_steps=cfg['total_steps'])
            for f,s,a in product(cfg['folds'],cfg['seed_list'],cfg['arms'])]
```

以下命令将在实现后提供，当前不能执行为真实训练：

```powershell
python scripts/run_rl.py preflight --config configs/rl/ppo-fixed-daily.yaml
python scripts/run_rl.py smoke --config configs/rl/ppo-fixed-daily.yaml --synthetic
python scripts/run_rl.py prepare --config configs/rl/ppo-fixed-daily.yaml
python scripts/run_rl.py train --config configs/rl/ppo-fixed-daily.yaml --run-id fold_1-seed7-E0
python scripts/run_rl.py evaluate --config configs/rl/ppo-fixed-daily.yaml --scope development
python scripts/run_rl.py report --config configs/rl/ppo-fixed-daily.yaml
```

`smoke --synthetic` 固定种子和长度，不进入真实路径；prepare在G1失败时输出缺失证据清单并退出。runner在真实train前检查G0—G5；记录100决策计时和资源建议，未确认资源时停止。真实执行开关须明确授权后更新，不能为了让测试通过而默认开启。设置单模型2h/首批24h等总计划建议，数值写入配置并明示待执行确认；触及上限保存未完成状态，不自动追加后台任务。

首批E0/E1/E2配对使用同seed初值；每折各自冻结预处理和B_f；E3直接加载E0且创建独立账本，不能将E0收益序列事后缩放冒充执行。最终区间默认不可读；评估命令不生成训练图或更新归一化。
- [ ] 合成矩阵运行2臂×1seed×1小折，模拟崩溃和预算耗尽，确认不会覆盖/重复训练/调用测试；运行 `python -m pytest tests/unit/rl/test_runner.py tests/integration/rl/test_matrix.py -q`。
- [ ] 提交建议 `feat: 增加独立RL运行入口和有限预算状态机`。

## Task 12：日收益、配对评价与交付清单

**Files:** 新建 `src/cvar_portfolio/rl/evaluation.py`；测试 `tests/unit/rl/test_evaluation.py`、`tests/integration/rl/test_report.py`；修改 README/AGENTS/项目说明/版本记录仅记录实际完成项。

**Interfaces:** `metrics_from_nav(nav: np.ndarray, alpha: float=.95) -> dict`；`paired_intervals(returns_a: np.ndarray, returns_b: np.ndarray, seed: int=20240101, draws: int=1000, mean_block: int=20) -> dict`；`build_rl_report(run_root: Path, output: Path) -> dict`。配对数组为种子×同日期，不把种子×日期展平当作独立样本。

- [ ] 写失败测试，检查第一个真实收益不能被当作anchor丢掉。

```python
import numpy as np
import pytest
from cvar_portfolio.rl.evaluation import metrics_from_nav

def test_two_intervals_include_first_loss():
    m = metrics_from_nav(np.array([100.,90.,99.]))
    assert m['n_returns'] == 2
    assert m['total_return'] == pytest.approx(-.01)
    assert m['max_drawdown'] == pytest.approx(.10)
    assert m['cvar_95'] == pytest.approx(.10)
```

- [ ] 运行 `python -m pytest tests/unit/rl/test_evaluation.py -q`。
- [ ] 实现 N+1 个净值对应 N 个收益的统一口径，annualized_return=`(V_N/V_0)^(252/N)−1`，maxdrawdown为正幅度；净日收益统一使用 `V[t+1]/V[t]−1`。Sharpe研究无风险代理为0、std用ddof=1；分母0或样本不足返回null与reason，不返回无限大或把undefined记为优秀数值。

```python
returns = nav[1:] / nav[:-1] - 1.
total_return = float(nav[-1] / nav[0] - 1.)
annualized_return = float((nav[-1] / nav[0]) ** (252. / len(returns)) - 1.)
dd = 1. - nav / np.maximum.accumulate(nav)
realized_cvar = cvar_loss(-returns, alpha)
```

Sortino分母取全样本 `sqrt(mean(min(r,0)^2))`，Calmar=年化净收益/最大回撤；风险层残差与未来实现损失分别报告。CVaR对所有臂使用同一置信度和完整有效评估期，滚动252统计单列，不能用不同窗口直接相减。

配对stationary bootstrap：同一次重采样用同一日期索引作用于全部seed和两臂，块均长20、1000次、seed20240101；每次从重采样日收益重建净值，复算指标后按seed均值给区间。报告这是给定三个seed的时间不确定性，不是完整随机初始化不确定性；单独列各seed、各折、范围和配对方向。跨折不拼造连续净值，折内独立报告，再按明确规则汇总。

报告包括：数据指纹与非盲事实、27训练/36评估状态、完整期覆盖、收益风险主表、股债现金暴露/换手费用、目标/实际/实现三类风险、失败和不可行、种子稳定性、模型容量及耗时、全部文件哈希。失败/缺失条目不可按零收益填充或直接删除；未完整完成的臂不进完整期排名。
- [ ] 验证相同两序列配对差异0、首日亏损、无交易净值守恒、不同日期集合拒绝对比、缺失运行报告标不完整；运行 `python -m pytest tests/unit/rl tests/integration/rl -q`。新模块测试通过后仅做一次 `python -m pytest -q` 全量回归；若无新失败/改动不反复重复测试。
- [ ] 提交建议 `feat: 交付RL配对评价与可复核报告`；创建实际实施验收报告，列真实测试命令与结果。无金融实测时不得晋升模型。

## 实施完成定义

- [ ] 12任务代码和新测试落地，合成链路通过且当前工程回归通过。
- [ ] 股债数据、股票池、资源及执行权限满足G0—G5，或者明确停在未满足门，不能把工程完成写成实证完成。
- [ ] 真实矩阵仅在有限协议下执行；全量产物与失败可追溯，最终区间未用于选参。
- [ ] 评价可以得出PPO无增量或风控存在收益代价；未满足晋升规则时保持无正式最优模型。
