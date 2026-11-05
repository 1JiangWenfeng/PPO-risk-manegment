# Stage 5 Evaluation and Reporting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Run the frozen core comparisons and robustness checks, compute risk-first metrics and paired block-bootstrap uncertainty, and generate reproducible classroom-report artifacts.

**Architecture:** Evaluation reads immutable backtest artifacts; it never imports training or optimizer internals. A pipeline runner creates locked experiment manifests, while report code only reads completed runs and therefore cannot modify model selection.

**Tech Stack:** Python 3.11, Polars, pandas, NumPy/SciPy, Matplotlib, Seaborn, PyYAML, pytest.

## Global Constraints

- Core strategies: main LambdaRank+HMM+hard dynamic CVaR; static-CVaR state ablation; fixed-factor alpha ablation; dynamic soft-CVaR ablation.
- Internal comparisons: LightGBM regression and volatility-drawdown rule baseline.
- Risk metrics are primary; returns are secondary; report gross and net results.
- CVaR budget violations have three distinct layers: target solver, post-execution actual-weight, and rolling realized diagnostic.
- Paired stationary bootstrap uses mean block length 20, 1,000 repetitions, fixed seed, and 95% confidence intervals; 10/40 are statistical sensitivities.
- Main robustness: 90%/252, 95%/504, costs 5/20/30bp, turnover 30/70%, pools 500/1,000, candidates 30/50/80, one factor at a time.
- Final test stays 2024-01 through 2026-09 and cannot alter the frozen configuration.

## Review Focus

1. Metrics must use the same date intersection for paired strategy comparisons and must disclose missing dates.
2. Maximum drawdown and rolling CVaR are path-dependent; bootstrap must reconstruct each sampled path before recomputing them.
3. Annualization, zero risk-free rate, downside deviation, and loss sign conventions must be consistent and tested.
4. Target, actual, and realized budget violations must remain separate through tables and plots.
5. A rerun with the same source/config/seed must produce identical metric tables and artifact hashes.

---

### Task 1: Risk-First Metrics and Core Comparison Tables

**Files:**
- Create: `src/cvar_portfolio/evaluation/__init__.py`
- Create: `src/cvar_portfolio/evaluation/metrics.py`
- Create: `src/cvar_portfolio/evaluation/comparisons.py`
- Test: `tests/unit/evaluation/test_metrics.py`
- Test: `tests/unit/evaluation/test_comparisons.py`

**Interfaces:**
- Produces: `compute_metrics(daily: pl.DataFrame, weekly: pl.DataFrame, *, risk_free: float=0.0) -> MetricSet`
- Produces: `build_core_comparisons(runs: dict[str, BacktestArtifacts]) -> ComparisonBundle`
- MetricSet includes CVaR95, maximum drawdown/duration, worst day/week, three violation layers, stress-state metrics, annualized return/volatility, Sharpe, Sortino, Calmar, turnover, cost, cash, fill, unfilled notional, and failure counts.

- [ ] **Step 1: Write failing sign, annualization, drawdown, and alignment tests**

Pin every metric on small hand-calculated return paths; assert losses yield positive CVaR magnitude; zero risk-free rate; weekly worst return uses market-week grouping; drawdown duration is correct; comparisons use paired date intersections and report dropped dates; the three violation layers remain separate columns.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/evaluation/test_metrics.py tests/unit/evaluation/test_comparisons.py -v`  
Expected: FAIL on missing evaluation functions.

- [ ] **Step 3: Implement metrics and named core questions**

Comparison IDs must be `regime_value`, `alpha_value`, and `hard_vs_soft`; each stores treatment, control, hypothesis, primary risk metrics, secondary return metrics, and common date range.

- [ ] **Step 4: Verify focused tests**

Run: `python -m pytest tests/unit/evaluation/test_metrics.py tests/unit/evaluation/test_comparisons.py -v && ruff check src/cvar_portfolio/evaluation`  
Expected: PASS.

- [ ] **Step 5: Commit metrics**

```powershell
git add src/cvar_portfolio/evaluation tests/unit/evaluation
git commit -m "feat: add risk-first portfolio evaluation"
```

### Task 2: Paired Stationary Block Bootstrap

**Files:**
- Create: `src/cvar_portfolio/evaluation/bootstrap.py`
- Test: `tests/unit/evaluation/test_bootstrap.py`
- Test: `tests/integration/test_paired_bootstrap.py`

**Interfaces:**
- Produces: `paired_stationary_bootstrap(treatment: np.ndarray, control: np.ndarray, *, mean_block: int, repetitions: int, seed: int, metrics: list[str]) -> BootstrapResult`
- BootstrapResult includes observed differences, replicate distributions, percentile 95% intervals, seed, block length, repetitions, and paired dates.

- [ ] **Step 1: Write failing pairing, block, reproducibility, and path-metric tests**

Assert both strategies receive identical resampled indices; generated stationary blocks have the configured mean behavior; fixed seed reproduces replicates; constant treatment-control difference yields matching mean-return difference; CVaR, Sharpe, and maximum drawdown are recomputed per replicate rather than bootstrapping precomputed scalars.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/evaluation/test_bootstrap.py tests/integration/test_paired_bootstrap.py -v`  
Expected: FAIL on missing bootstrap implementation.

- [ ] **Step 3: Implement paired stationary bootstrap with explicit finite-sample checks**

Reject unequal dates, NaNs after alignment, nonpositive block length, and too-short samples with a clear error. Use an internal configurable repetition count in unit tests and 1,000 only in experiment config.

- [ ] **Step 4: Verify bootstrap and metric suites**

Run: `python -m pytest tests/unit/evaluation tests/integration/test_paired_bootstrap.py -v`  
Expected: PASS and deterministic result hashes for a fixed seed.

- [ ] **Step 5: Commit bootstrap inference**

```powershell
git add src/cvar_portfolio/evaluation/bootstrap.py tests/unit/evaluation/test_bootstrap.py tests/integration/test_paired_bootstrap.py
git commit -m "feat: add paired block bootstrap comparisons"
```

### Task 3: Frozen Experiment Matrix and Pipeline Runner

**Files:**
- Create: `configs/ablations/static_cvar.yaml`
- Create: `configs/ablations/factor_alpha.yaml`
- Create: `configs/ablations/soft_cvar.yaml`
- Create: `configs/ablations/rule_regime.yaml`
- Create: `configs/robustness/risk.yaml`
- Create: `configs/robustness/cost.yaml`
- Create: `configs/robustness/turnover.yaml`
- Create: `configs/robustness/universe.yaml`
- Create: `src/cvar_portfolio/pipeline/__init__.py`
- Create: `src/cvar_portfolio/pipeline/stages.py`
- Create: `src/cvar_portfolio/pipeline/run.py`
- Create: `scripts/run_experiment.py`
- Test: `tests/integration/test_experiment_matrix.py`
- Test: `tests/integration/test_pipeline_resume.py`

**Interfaces:**
- Produces: `build_experiment_matrix(main: ExperimentConfig, overlays: list[Path]) -> list[RunSpec]`
- Produces: `run_pipeline(spec: RunSpec, *, resume: bool=True) -> RunManifest`
- Produces: `verify_manifest(run_id: str) -> VerificationReport`

- [ ] **Step 1: Write failing matrix, immutable-test, and resume tests**

Assert exactly four core strategies are present; every robustness run changes one approved dimension only; test-start date and frozen model hashes cannot be overlaid; duplicate run hashes collapse; resume skips verified stages but reruns a corrupt/mismatched artifact and all dependents; manifests include source/config/code/artifact hashes.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/integration/test_experiment_matrix.py tests/integration/test_pipeline_resume.py -v`  
Expected: FAIL on missing pipeline functions/configs.

- [ ] **Step 3: Implement stage DAG, overlays, locking, and resumability**

The runner must support `validate`, `test`, and `verify-manifest` modes. `test` refuses to start unless validation selections and all required configuration hashes are frozen.

- [ ] **Step 4: Verify pipeline tests and CLI help**

Run: `python -m pytest tests/integration/test_experiment_matrix.py tests/integration/test_pipeline_resume.py -v; python scripts/run_experiment.py --help`  
Expected: tests PASS and CLI lists config, mode, run-id, resume, and dry-run options.

- [ ] **Step 5: Commit experiment orchestration**

```powershell
git add configs/ablations configs/robustness src/cvar_portfolio/pipeline scripts/run_experiment.py tests/integration/test_experiment_matrix.py tests/integration/test_pipeline_resume.py
git commit -m "feat: add frozen experiment matrix and pipeline runner"
```

### Task 4: Figures, Tables, and Reproducible Report Builder

**Files:**
- Create: `src/cvar_portfolio/evaluation/plots.py`
- Create: `src/cvar_portfolio/evaluation/report.py`
- Create: `scripts/build_report.py`
- Test: `tests/unit/evaluation/test_plots.py`
- Test: `tests/integration/test_report_builder.py`

**Interfaces:**
- Produces: `build_figures(bundle: ComparisonBundle, output_dir: Path) -> list[ArtifactManifest]`
- Produces: `build_report(run_ids: list[str], output_dir: Path) -> ReportManifest`
- Required figures: net/gross NAV and drawdown, rolling empirical CVaR and budgets, state probabilities, cash/holdings, turnover/cost/fill, and core comparison CIs.
- Required tables: data audit, validation folds, HMM diagnostics, alpha metrics, main OOS metrics, three core ablations, robustness, execution/solver diagnostics, and bootstrap intervals.

- [ ] **Step 1: Write failing required-artifact and provenance tests**

Assert every required figure/table ID exists; titles and axes distinguish gross/net and target/actual/realized risk; tables include date ranges, units, costs, and strategy IDs; report manifest links every cell/figure to source run hashes; missing core run stops report generation.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/evaluation/test_plots.py tests/integration/test_report_builder.py -v`  
Expected: FAIL on missing report code.

- [ ] **Step 3: Implement deterministic artifacts and verify-only mode**

Write compact CSV/Parquet tables and PNG/PDF figures; do not embed raw model/data artifacts. Negative results receive the same table/figure set as positive results and must not be filtered by significance.

- [ ] **Step 4: Verify Stage 5 and full-project gates**

Run: `python -m pytest -q; ruff check src tests scripts; python scripts/build_report.py --fixtures tests/fixtures/report_runs --verify-only`  
Expected: all tests pass, lint is clean, and verification reports all required artifacts with valid hashes.

- [ ] **Step 5: Commit Stage 5**

```powershell
git add src/cvar_portfolio/evaluation scripts/build_report.py tests/unit/evaluation tests/integration/test_report_builder.py
git commit -m "feat: add reproducible evaluation and report artifacts"
```
