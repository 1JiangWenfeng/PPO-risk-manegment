# CVaR ML Portfolio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Build a leakage-safe, reproducible weekly A-share portfolio research pipeline with HMM market regimes, LightGBM LambdaRank stock selection, dynamic CVaR risk control, VWAP execution simulation, and block-bootstrap evaluation.

**Architecture:** A `src/cvar_portfolio` Python package passes versioned Parquet tables and typed records through five independently testable stages. Models remain modular: regime probabilities and stock scores are inputs to a convex optimizer, not an end-to-end differentiable graph. Every table carries `as_of_date`, and the final walk-forward runner is the only component allowed to advance simulated time.

**Tech Stack:** Python 3.11, Polars/PyArrow, NumPy/SciPy, scikit-learn, hmmlearn, LightGBM, CVXPY with CLARABEL and OSQP, pandas for small result tables, Matplotlib/Seaborn, PyYAML, pytest, Ruff.

**Approved design:** `docs/superpowers/specs/2026-11-05-cvar-ml-portfolio-design.md`

## Global Constraints

- Input data is `A股数据集.parquet`; never modify this file in place.
- Weekly signals use the last valid trading day; execution is the next trading day at VWAP.
- The main universe is the trailing-20-day average-amount top 1,000 after point-in-time eligibility filters; Top-50 enters optimization.
- The main stock model is LightGBM LambdaRank with 20 cross-sectional label bins; ordinary LightGBM regression is an ablation.
- The main regime model is a three-state Gaussian HMM; volatility-drawdown rules are the baseline; filtered probabilities only.
- The main risk method is 95% CVaR with 252 equal-weight historical daily scenarios and probability-weighted state budgets.
- The main optimizer is long-only with cash, state cash floors and stock caps, 50% one-way turnover including cash, and gradual old-holding exit.
- Main trading cost is 10bp per side on actual traded notional; 5/20/30bp are sensitivities.
- Validation is one year per fold for 2021, 2022, and 2023; final test is 2024-01 through 2026-09; monthly point-in-time retraining; six-year maximum training window.
- Final-test configuration is immutable. No task may select parameters using final-test outcomes.
- Every implementation task follows red-green-refactor and ends with its focused tests plus the previously completed stage suite.
- Data, caches, generated models, and results are excluded from Git; source, configuration, tests, and compact manifests are versioned.

## Review Focus

1. **Time leakage at monthly retraining and HMM history generation:** tests in Stage 2 Task 3 and Stage 3 Task 3 must prove predictions are invariant to data appended after `as_of_date`.
2. **Invalid/missing VWAP and failed sells:** tests in Stage 4 Task 3 must prove failed buys remain cash, failed sells remain holdings, buys are pro-rata scaled, and cash never becomes negative.
3. **Optimizer infeasibility from old holdings, caps, and turnover:** tests in Stage 4 Task 2 must pin the ordered relaxation policy and forbid unconstrained fallback.
4. **Risk-history-ineligible new and old holdings:** tests in Stage 1 Task 3 and Stage 4 Task 1 must prove candidates are backfilled by rank and old positions are forced toward zero without disappearing from the ledger.
5. **Paired statistics on path-dependent metrics:** tests in Stage 5 Task 2 must keep strategy dates paired and recompute CVaR, Sharpe, and maximum drawdown inside every bootstrap replicate.

---

## File Structure

```text
pyproject.toml
.gitignore
configs/
  main.yaml
  ablations/*.yaml
  robustness/*.yaml
src/cvar_portfolio/
  config.py                 # schema and immutable experiment configuration
  contracts.py              # shared typed records and table schemas
  paths.py                  # workspace-safe input/output paths and run IDs
  data/{calendar,audit,panel,universe,labels}.py
  features/{stock,market,transforms}.py
  regime/{hmm,rules,walkforward,diagnostics}.py
  alpha/{dataset,factors,lambdarank,regression,walkforward}.py
  risk/{scenarios,cvar,budgets}.py
  portfolio/{optimizer,relaxation}.py
  backtest/{execution,ledger,engine}.py
  evaluation/{metrics,comparisons,bootstrap,plots}.py
  pipeline/{stages,run}.py
tests/
  unit/                     # deterministic component tests
  integration/              # miniature end-to-end temporal tests
scripts/
  run_stage.py
  run_experiment.py
  build_report.py
```

Each module owns one responsibility. Cross-module calls use the exact public interfaces named in the stage plans; private helpers remain implementation choices.

## Stage Documents and Gates

| Stage | Plan | Independently testable deliverable | Exit gate |
|---|---|---|---|
| 1 | `2026-11-05-stage-1-data-contracts.md` | Audited point-in-time panel, calendar, universe, labels, manifests | Data quality and anti-leakage tests pass |
| 2 | `2026-11-05-stage-2-features-regimes.md` | Stock/market features and point-in-time HMM/rule probabilities | Appended-future invariance and state diagnostics pass |
| 3 | `2026-11-05-stage-3-alpha-models.md` | Factor, LambdaRank, regression scores under monthly walk-forward CV | Query groups, label bins, folds, and score artifacts pass |
| 4 | `2026-11-05-stage-4-portfolio-backtest.md` | Hard/soft CVaR portfolios, execution ledger, daily NAV | Constraint, fallback, cash, cost, and accounting tests pass |
| 5 | `2026-11-05-stage-5-evaluation-reporting.md` | Core ablations, robust metrics, bootstrap CIs, report artifacts | Full locked test run and reproducibility check pass |

Stages execute in order. A later stage may start only after the previous exit gate passes and its artifact schemas are frozen. If an interface changes, rerun all downstream stage suites.

## Execution Sequence

1. Execute Stage 1 and review the audit before model work.
2. Execute Stage 2 and inspect regime occupancy/stability before exposing probabilities to stock models.
3. Execute Stage 3 using validation folds only; freeze selected parameters and configuration hash.
4. Execute Stage 4 first on synthetic data, then on validation artifacts; verify accounting identities before full backtests.
5. Execute Stage 5, lock the final-test run, then generate tables and figures without modifying model configuration.

## Final Verification

Run after all five stage gates pass:

```powershell
python -m pytest -q
ruff check src tests scripts
python scripts/run_experiment.py --config configs/main.yaml --mode verify-manifest
python scripts/build_report.py --run-id <locked_run_id> --verify-only
```

Expected: all tests pass; Ruff reports no errors; experiment manifest verifies input/config/artifact hashes; report verification finds every required strategy, metric, comparison, sensitivity, and figure.

## Commit Policy

If execution starts outside a Git repository, initialize one before Task 1, add data/results/model/cache paths to `.gitignore`, and verify `A股数据集.parquet` is not staged. Each task's commit is made only after its focused tests and all prior stage tests pass. Never commit generated data or trained models.
