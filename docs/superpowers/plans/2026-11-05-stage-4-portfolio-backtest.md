# Stage 4 Portfolio and Backtest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Convert point-in-time scores and regime probabilities into feasible CVaR-controlled target weights, simulate VWAP execution, and produce an accounting-consistent daily portfolio ledger.

**Architecture:** Risk modules create scenarios and budgets; a pure optimizer maps current state to target weights; a separate execution engine applies next-day information and costs; the ledger and daily valuation engine never alter model decisions.

**Tech Stack:** Python 3.11, NumPy, Polars, CVXPY, CLARABEL, OSQP, pytest.

## Global Constraints

- Main CVaR is 95%/252 equal-weight historical daily scenarios; cash return is zero.
- State budget, cash floor, and per-stock cap are probability-weighted; state values come from approved config.
- Objective is score-percentile return minus `gamma * ||w||²`; scores are not expected returns.
- Turnover is `0.5 * L1` over the complete asset vector including cash; main cap is 50%.
- Old holdings outside Top-50 have score zero, cannot increase, and remain in the ledger.
- Risk-history-invalid new candidates are replaced by lower-ranked eligible names; invalid old holdings target zero.
- Signal-time optimization cannot read next-day tradability. Execution sells first, then pro-rata scales buys to available cash; cash never becomes negative.
- Costs are charged on actual buy and sell notional; main rate is 0.001 per side.

## Review Focus

1. CVaR linearization and empirical CVaR must agree on hand-calculated loss scenarios.
2. Cash-inclusive turnover and transaction-cost reserve must be consistent for cash-to-stock and stock-to-stock moves.
3. Existing holdings, cap conflicts, and forced exits must follow the exact relaxation order and never vanish.
4. Failed sells plus otherwise valid buys must not create negative cash; buy scaling must be deterministic.
5. Daily NAV must reconcile previous NAV, asset returns, trades, and costs across signal, execution, and nontrade days.

---

### Task 1: Historical Scenarios, Empirical CVaR, and State Budgets

**Files:**
- Create: `src/cvar_portfolio/risk/__init__.py`
- Create: `src/cvar_portfolio/risk/scenarios.py`
- Create: `src/cvar_portfolio/risk/cvar.py`
- Create: `src/cvar_portfolio/risk/budgets.py`
- Test: `tests/unit/risk/test_scenarios.py`
- Test: `tests/unit/risk/test_cvar.py`
- Test: `tests/unit/risk/test_budgets.py`

**Interfaces:**
- Produces: `build_scenarios(panel, assets, as_of_date, window, min_valid=.90) -> ScenarioMatrix`
- Produces: `empirical_cvar(returns: np.ndarray, alpha: float) -> float`
- Produces: `calibrate_budget_scale(training_returns, config: BudgetGrid) -> BudgetScale`
- Produces: `state_weighted_budget(probabilities, scale, multipliers) -> float`

- [ ] **Step 1: Write failing scenario-window, missingness, CVaR, and budget tests**

Assert scenarios end on `as_of_date` and contain exactly 252 rows; missing observations become zero only after validity is computed; invalid candidates are reported; empirical 90%/95% CVaR matches hand calculations; probability-weighted budgets and strict `stress < normal < low` order hold; budget scale uses training data only.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/risk -v`  
Expected: FAIL on missing risk functions.

- [ ] **Step 3: Implement risk inputs and budget grid**

Return asset order with every scenario matrix and reject mismatched weight vectors. Store scale date range, reference-strategy identity, multipliers, and selected alpha/window in diagnostics.

- [ ] **Step 4: Verify focused tests**

Run: `python -m pytest tests/unit/risk -v && ruff check src/cvar_portfolio/risk`  
Expected: PASS.

- [ ] **Step 5: Commit risk modules**

```powershell
git add src/cvar_portfolio/risk tests/unit/risk
git commit -m "feat: add historical scenarios and state risk budgets"
```

### Task 2: Hard and Soft CVaR Optimizers with Ordered Relaxation

**Files:**
- Create: `src/cvar_portfolio/portfolio/__init__.py`
- Create: `src/cvar_portfolio/portfolio/optimizer.py`
- Create: `src/cvar_portfolio/portfolio/relaxation.py`
- Test: `tests/unit/portfolio/test_optimizer.py`
- Test: `tests/unit/portfolio/test_relaxation.py`

**Interfaces:**
- Produces: `optimize_hard(request: OptimizationRequest) -> OptimizationResult`
- Produces: `optimize_soft(request: OptimizationRequest, rho: float) -> OptimizationResult`
- Produces: `solve_with_relaxation(request, method) -> OptimizationResult`
- `OptimizationResult` includes target stock/cash weights, objective terms, modeled CVaR, budget, turnover, all constraint residuals, solver/status, and relaxation events.

- [ ] **Step 1: Write failing objective, constraint, turnover, and relaxation tests**

On small convex fixtures assert weights plus cash equal one; long-only, cash floor, state cap, no-add old holdings, CVaR hard bound, and cost reserve hold; cash-to-stock 100% gives turnover 100%; soft method can exceed budget and records excess; infeasible fixtures relax old-holding cap first, turnover second, then return no-trade.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/portfolio -v`  
Expected: FAIL on missing optimizer interfaces.

- [ ] **Step 3: Implement CVXPY formulations and post-solve verification**

Use CLARABEL as primary and OSQP only where the formulated problem is supported; never accept a solver's success flag without recomputing residuals. Soft penalty uses the same Rockafellar-Uryasev variables and `rho * positive_part(CVaR-B)`.

- [ ] **Step 4: Verify optimizer tests across installed solvers**

Run: `python -m pytest tests/unit/portfolio -v && ruff check src/cvar_portfolio/portfolio`  
Expected: PASS; hard solutions satisfy configured numerical tolerances and every relaxation is explicit.

- [ ] **Step 5: Commit optimizers**

```powershell
git add src/cvar_portfolio/portfolio tests/unit/portfolio
git commit -m "feat: add dynamic hard and soft CVaR optimizers"
```

### Task 3: VWAP Execution and Cash/Holdings Ledger

**Files:**
- Create: `src/cvar_portfolio/backtest/__init__.py`
- Create: `src/cvar_portfolio/backtest/ledger.py`
- Create: `src/cvar_portfolio/backtest/execution.py`
- Test: `tests/unit/backtest/test_ledger.py`
- Test: `tests/unit/backtest/test_execution.py`

**Interfaces:**
- Produces: `execute_targets(ledger: PortfolioLedger, targets: TargetWeights, market: ExecutionSnapshot, cost_rate: float) -> ExecutionResult`
- Produces: immutable `PortfolioLedger.apply(result: ExecutionResult) -> PortfolioLedger`
- Execution result includes desired/filled shares, VWAP, buy/sell notional, costs, unfilled reason/notional, fill rate, and target-actual deviation.

- [ ] **Step 1: Write failing sell-first, invalid-trade, buy-scaling, and conservation tests**

Assert invalid buy leaves cash; invalid sell retains shares; sell proceeds fund buys; insufficient cash scales all valid buys pro rata; actual per-side cost is exact; cash never goes negative; shares and cash reconcile before/after; no execution-time reoptimization or substitute symbol occurs.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/backtest/test_ledger.py tests/unit/backtest/test_execution.py -v`  
Expected: FAIL on missing ledger/execution interfaces.

- [ ] **Step 3: Implement immutable ledger and deterministic execution order**

Use shares and cash internally; derive weights from current NAV. Reject stale target NAVs and duplicate symbols. Preserve unfilled orders as audit records, not live orders automatically carried to later dates.

- [ ] **Step 4: Verify execution and optimizer suites**

Run: `python -m pytest tests/unit/backtest tests/unit/portfolio -v`  
Expected: PASS.

- [ ] **Step 5: Commit execution engine**

```powershell
git add src/cvar_portfolio/backtest tests/unit/backtest
git commit -m "feat: add VWAP execution and portfolio ledger"
```

### Task 4: Daily Valuation and Walk-Forward Backtest Engine

**Files:**
- Create: `src/cvar_portfolio/backtest/engine.py`
- Create: `tests/integration/test_backtest_engine.py`
- Create: `tests/integration/test_backtest_accounting.py`

**Interfaces:**
- Produces: `run_backtest(inputs: BacktestInputs, strategy: StrategySpec, config: ExperimentConfig) -> BacktestArtifacts`
- Artifacts: daily NAV/returns, weekly target and actual weights, trades, costs, unfilled orders, cash, solver logs, target/actual CVaR audits, and manifest.

- [ ] **Step 1: Write failing miniature timeline and accounting tests**

Use a two-stock, three-week fixture spanning signal/execution/nontrade days. Assert decisions cannot access execution rows; prices drift pre-trade weights; stale close carries at most five market days then zero-writes; NAV identity holds daily; target and actual scenario CVaR are separately recorded; identical inputs/config produce identical hashes.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/integration/test_backtest_engine.py tests/integration/test_backtest_accounting.py -v`  
Expected: FAIL on missing engine.

- [ ] **Step 3: Implement the event loop and artifact writer**

Order events as close valuation → signal after close → next-day sell/buy execution → close valuation, with explicit timestamps in logs. A strategy receives only its as-of slice and current ledger; enforce this with an input view rather than convention.

- [ ] **Step 4: Verify Stage 4 gate**

Run: `python -m pytest tests/unit/risk tests/unit/portfolio tests/unit/backtest tests/integration/test_backtest_engine.py tests/integration/test_backtest_accounting.py -v`  
Expected: PASS; every miniature NAV row reconciles, no cash is negative, and all constraint/relaxation/execution deviations are present.

- [ ] **Step 5: Commit Stage 4**

```powershell
git add src/cvar_portfolio/backtest/engine.py tests/integration/test_backtest_engine.py tests/integration/test_backtest_accounting.py
git commit -m "feat: add leakage-safe portfolio backtest engine"
```
