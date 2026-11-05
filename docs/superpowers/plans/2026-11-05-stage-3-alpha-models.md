# Stage 3 Alpha Models Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Generate comparable fixed-factor, LambdaRank, and regression stock scores using the approved annual folds and monthly point-in-time retraining.

**Architecture:** A single dataset builder joins Stage 1 labels, Stage 2 stock features, and point-in-time regime probabilities. Each alpha model implements the same fit/score protocol; the walk-forward coordinator owns folds, purge, retraining, artifacts, and parameter selection.

**Tech Stack:** Python 3.11, Polars, pandas, NumPy, LightGBM, scikit-learn, pytest.

## Global Constraints

- LambdaRank query group is one weekly signal date; relevance labels are integers 0–19.
- Main model selection uses NDCG@50, weekly Rank IC, ICIR, and cross-fold stability.
- Regression predicts continuous executable one-week VWAP return; its output is ranked identically before Top-50 selection.
- Fixed factors and signs are exactly those in Design §9.3 and are equal-weighted after cross-sectional percentile transforms.
- Folds: train 2017–2020/validate 2021; train through 2021/validate 2022; train through 2022/validate 2023; purge at least five market days.
- Within validation and test years, retrain on the first signal of each month using only labels fully realized by that date; maximum final-test window is six years.
- Final test is not run until all alpha and downstream parameters are frozen.

## Review Focus

1. LightGBM group lengths must exactly match date-sorted rows and must never mix dates.
2. A label whose exit VWAP is not known at the retraining cutoff must be excluded even if its signal date is old enough.
3. Fold purge must operate on market trading dates, not calendar days or row counts per stock.
4. Missing features must exclude only affected stock-weeks while retaining valid query groups with enough members.
5. Scores from different models must become deterministic within-date percentiles with a fixed tie-break.

---

### Task 1: Alpha Dataset, Fold Schedule, and Ranking Metrics

**Files:**
- Create: `src/cvar_portfolio/alpha/__init__.py`
- Create: `src/cvar_portfolio/alpha/dataset.py`
- Create: `src/cvar_portfolio/alpha/metrics.py`
- Test: `tests/unit/alpha/test_dataset.py`
- Test: `tests/unit/alpha/test_metrics.py`

**Interfaces:**
- Consumes: weekly universes, stock features, labels, regime probabilities
- Produces: `build_alpha_dataset(...) -> AlphaDataset`
- Produces: `make_annual_folds(calendar: pl.DataFrame, config: CVConfig) -> list[TemporalFold]`
- Produces: `ranking_metrics(frame: pl.DataFrame, *, score_col: str, label_col: str, k: int=50) -> RankingMetrics`
- `AlphaDataset.training_slice(as_of_date: date, max_years: int | None) -> AlphaDataset` excludes unrealized labels by `exit_date`.

- [ ] **Step 1: Write failing join, group, purge, and metric tests**

Assert one-to-one joins; date-sorted group sizes sum to rows; a label exiting on/after cutoff is absent; exact three folds and five-trading-day purge; NDCG@50 and Rank IC match hand-calculated examples; groups with fewer than two valid labels are omitted and audited.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/alpha/test_dataset.py tests/unit/alpha/test_metrics.py -v`  
Expected: FAIL on missing dataset and metric interfaces.

- [ ] **Step 3: Implement dataset contracts and temporal folds**

Keep model feature names in a versioned ordered list. Reject duplicate keys, missing regime probabilities, noninteger relevance labels, and group-length mismatches before invoking LightGBM.

- [ ] **Step 4: Verify focused tests**

Run: `python -m pytest tests/unit/alpha/test_dataset.py tests/unit/alpha/test_metrics.py -v && ruff check src/cvar_portfolio/alpha`  
Expected: PASS.

- [ ] **Step 5: Commit alpha contracts**

```powershell
git add src/cvar_portfolio/alpha tests/unit/alpha
git commit -m "feat: add temporal alpha datasets and ranking metrics"
```

### Task 2: Fixed-Factor, LambdaRank, and Regression Implementations

**Files:**
- Create: `src/cvar_portfolio/alpha/base.py`
- Create: `src/cvar_portfolio/alpha/factors.py`
- Create: `src/cvar_portfolio/alpha/lambdarank.py`
- Create: `src/cvar_portfolio/alpha/regression.py`
- Test: `tests/unit/alpha/test_factors.py`
- Test: `tests/unit/alpha/test_models.py`

**Interfaces:**
- Produces: `AlphaModel.fit(dataset: AlphaDataset) -> AlphaModel`
- Produces: `AlphaModel.score(dataset: AlphaDataset) -> pl.DataFrame[signal_date, ts_code, raw_score, score_percentile, model_id]`
- Produces: `FixedFactorModel`, `LambdaRankModel`, and `RegressionModel` implementing the protocol.

- [ ] **Step 1: Write failing factor-sign, group-forwarding, and score-ranking tests**

Assert momentum raises and volatility/drawdown/illiquidity lower factor score; factor weights are equal; LambdaRank receives exact group lengths and integer relevance; regression receives continuous returns; percentile ranks lie in `[0,1]`, are deterministic under ties using `ts_code`, and put the best raw score highest.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/alpha/test_factors.py tests/unit/alpha/test_models.py -v`  
Expected: FAIL on missing alpha models.

- [ ] **Step 3: Implement the shared protocol and three models**

Keep exact finite hyperparameter grids in `configs/main.yaml`; expose LightGBM feature importance and best iteration as diagnostics. Do not let the regression model reuse 20-bin labels as its target.

- [ ] **Step 4: Verify all alpha unit tests**

Run: `python -m pytest tests/unit/alpha -v && ruff check src/cvar_portfolio/alpha`  
Expected: PASS.

- [ ] **Step 5: Commit model implementations**

```powershell
git add src/cvar_portfolio/alpha configs/main.yaml tests/unit/alpha
git commit -m "feat: add factor and LightGBM stock ranking models"
```

### Task 3: Monthly Alpha Walk-Forward and Validation Selection

**Files:**
- Create: `src/cvar_portfolio/alpha/walkforward.py`
- Create: `src/cvar_portfolio/alpha/selection.py`
- Create: `configs/ablations/regression.yaml`
- Test: `tests/integration/test_alpha_walkforward.py`
- Test: `tests/integration/test_alpha_selection.py`

**Interfaces:**
- Produces: `run_alpha_walkforward(dataset: AlphaDataset, folds: list[TemporalFold], model_spec: AlphaModelSpec) -> ScoreArtifact`
- Produces: `select_alpha_spec(results: list[ValidationResult], policy: SelectionPolicy) -> FrozenAlphaSpec`
- Score artifact includes `training_end_date`, `model_id`, `config_hash`, feature list, group diagnostics, and every validation prediction exactly once.

- [ ] **Step 1: Write failing monthly schedule, cutoff, and selection tests**

Assert model IDs change only on each month's first signal; every fit's maximum label exit date is before its training cutoff; 2021/22/23 validation predictions appear once; six-year rolling truncation works; a parameter with one exceptional fold but poor stability loses to a stable alternative under the configured selection policy.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/integration/test_alpha_walkforward.py tests/integration/test_alpha_selection.py -v`  
Expected: FAIL on missing walk-forward and selection functions.

- [ ] **Step 3: Implement validation-only orchestration and freeze artifact**

The frozen spec records selected features, hyperparameters, seeds, fold metrics, tie-break decision, and hash. Add a guard that raises if any selection input date is in 2024 or later.

- [ ] **Step 4: Verify Stage 3 gate**

Run: `python -m pytest tests/unit/alpha tests/integration/test_alpha_walkforward.py tests/integration/test_alpha_selection.py tests/integration/test_regime_walkforward.py -v`  
Expected: PASS; all validation score prefixes remain unchanged after appending future rows, and no selection artifact contains final-test dates.

- [ ] **Step 5: Commit Stage 3**

```powershell
git add src/cvar_portfolio/alpha configs/ablations/regression.yaml tests/integration/test_alpha_walkforward.py tests/integration/test_alpha_selection.py
git commit -m "feat: add monthly alpha validation and freezing"
```
