# Stage 1 Data Contracts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Produce immutable, audited, point-in-time daily and weekly research tables from the existing A-share Parquet file.

**Architecture:** Configuration and shared contracts define every later interface. Data modules validate the source, build a market calendar, construct weekly point-in-time universes, and generate execution-aligned labels without importing any model code.

**Tech Stack:** Python 3.11, Polars, PyArrow, NumPy, PyYAML, pytest, Ruff.

## Global Constraints

- Read `A股数据集.parquet` without modifying it; write generated artifacts under configurable `artifacts/` paths.
- Preserve `ts_code` as string and normalize `trade_date` to `Date`.
- A signal date is the last observed market trading date in a calendar week; execution is the next market trading date.
- Point-in-time universe: at least 252 prior valid observations, at least 18 of the last 20, at least 4 valid-trading rows of the last 5, signal-day positive volume and amount, complete features, then top 1,000 by trailing-20-day average amount.
- Labels use entry VWAP on the first trading day after a signal and exit VWAP on the first trading day after the next signal; invalid entry or exit drops only that stock-week label.
- All outputs carry `as_of_date`, source hash, row count, date range, and schema version.

## Review Focus

1. Appending future rows must not alter an earlier universe or label eligibility inputs.
2. A stock with exactly 252 observations and boundary-valid 18/20 and 4/5 counts must be handled inclusively.
3. Nonpositive VWAP, volume, or amount must be distinguished from null values and audited.
4. A holiday-shortened week must still have one signal and one next-market-day execution date.
5. Duplicate `(ts_code, trade_date)` rows must stop the pipeline rather than be silently deduplicated.

---

### Task 1: Project Scaffold, Configuration, and Shared Contracts

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `configs/main.yaml`
- Create: `src/cvar_portfolio/__init__.py`
- Create: `src/cvar_portfolio/config.py`
- Create: `src/cvar_portfolio/contracts.py`
- Create: `src/cvar_portfolio/paths.py`
- Test: `tests/unit/test_config.py`
- Test: `tests/unit/test_contracts.py`

**Interfaces:**
- Produces: `load_config(path: Path) -> ExperimentConfig`
- Produces: `ExperimentConfig.fingerprint() -> str`
- Produces: `ArtifactManifest.build(path: Path, *, as_of_date: date, schema_version: str, config_hash: str) -> ArtifactManifest`
- Produces: canonical column constants for daily panel, weekly universe, labels, scores, weights, and ledger tables.

- [ ] **Step 1: Write failing configuration and manifest tests**

Test `test_main_config_contains_approved_primary_values` asserts weekly frequency, universe 1000, candidate 50, CVaR 0.95/252, turnover 0.50, cost 0.001, state cash floors `[0, .10, .30]`, caps `[.05, .04, .03]`, and test dates `2024-01-01`/`2026-09-30`. Test `test_manifest_hash_changes_when_config_changes` asserts deterministic hashes and mutation sensitivity. Test `test_output_path_cannot_escape_workspace` asserts `../` output is rejected.

- [ ] **Step 2: Run tests and confirm the missing-package failure**

Run: `python -m pytest tests/unit/test_config.py tests/unit/test_contracts.py -v`  
Expected: FAIL because `cvar_portfolio.config` and contracts do not exist.

- [ ] **Step 3: Implement the scaffold and exact public interfaces**

Use frozen dataclasses or equivalent immutable models. `.gitignore` must exclude `A股数据集.parquet`, `artifacts/`, `models/`, `results/`, caches, and local environments. `main.yaml` contains every approved primary value; no model/test code may duplicate these constants.

- [ ] **Step 4: Verify focused tests and lint**

Run: `python -m pytest tests/unit/test_config.py tests/unit/test_contracts.py -v && ruff check src/cvar_portfolio/config.py src/cvar_portfolio/contracts.py src/cvar_portfolio/paths.py`  
Expected: PASS and no Ruff errors.

- [ ] **Step 5: Commit the scaffold**

```powershell
git add pyproject.toml .gitignore configs/main.yaml src/cvar_portfolio tests/unit/test_config.py tests/unit/test_contracts.py
git commit -m "chore: scaffold reproducible portfolio research package"
```

### Task 2: Source Audit, Calendar, and Normalized Panel

**Files:**
- Create: `src/cvar_portfolio/data/__init__.py`
- Create: `src/cvar_portfolio/data/audit.py`
- Create: `src/cvar_portfolio/data/calendar.py`
- Create: `src/cvar_portfolio/data/panel.py`
- Create: `scripts/run_stage.py`
- Test: `tests/unit/data/test_audit.py`
- Test: `tests/unit/data/test_calendar.py`
- Test: `tests/integration/test_panel_build.py`

**Interfaces:**
- Consumes: `ExperimentConfig`, `ArtifactManifest`
- Produces: `audit_source(path: Path) -> DataAuditReport`
- Produces: `build_trading_calendar(dates: pl.Series) -> pl.DataFrame[trade_date, week_id, is_signal_date, next_trade_date]`
- Produces: `build_daily_panel(source: Path, output: Path, config: ExperimentConfig) -> ArtifactManifest`

- [ ] **Step 1: Write failing audit, boundary-calendar, and panel-schema tests**

Assert duplicate keys raise `DataContractError`; `y_ret_1d` equals lead-close return within tolerance on a fixture; a holiday-shortened week picks its last observed date; the final date has null `next_trade_date`; nonpositive VWAP/volume/amount counts are preserved in the audit; normalized panel is sorted and has the canonical schema.

- [ ] **Step 2: Run tests and confirm missing implementations**

Run: `python -m pytest tests/unit/data tests/integration/test_panel_build.py -v`  
Expected: FAIL on missing audit/calendar/panel functions.

- [ ] **Step 3: Implement audit, calendar, and streaming panel normalization**

Use lazy Parquet scans and partitioned output so the 10.9M-row source need not be collected at once. Stop on missing required columns, duplicate primary keys, unparsable dates, or impossible price/return units; report but do not silently remove nonpositive execution fields.

- [ ] **Step 4: Verify component and miniature integration tests**

Run: `python -m pytest tests/unit/data tests/integration/test_panel_build.py -v && ruff check src/cvar_portfolio/data scripts/run_stage.py`  
Expected: PASS and no Ruff errors.

- [ ] **Step 5: Commit the audited panel builder**

```powershell
git add src/cvar_portfolio/data scripts/run_stage.py tests/unit/data tests/integration/test_panel_build.py
git commit -m "feat: add audited point-in-time market panel"
```

### Task 3: Weekly Universe, Execution-Aligned Labels, and Stage Artifact

**Files:**
- Create: `src/cvar_portfolio/data/universe.py`
- Create: `src/cvar_portfolio/data/labels.py`
- Test: `tests/unit/data/test_universe.py`
- Test: `tests/unit/data/test_labels.py`
- Test: `tests/integration/test_stage1_artifacts.py`

**Interfaces:**
- Consumes: normalized panel and calendar manifests.
- Produces: `build_universe(panel: pl.LazyFrame, calendar: pl.DataFrame, *, as_of_date: date, config: ExperimentConfig) -> pl.DataFrame`
- Produces: `build_weekly_labels(panel: pl.LazyFrame, calendar: pl.DataFrame, config: ExperimentConfig) -> pl.DataFrame`
- Produces: universe columns `signal_date, ts_code, avg_amt_20, liquidity_rank, eligible, exclusion_reason`
- Produces: label columns `signal_date, entry_date, exit_date, ts_code, forward_vwap_return, relevance_20`.

- [ ] **Step 1: Write failing point-in-time universe and label tests**

Cover inclusive 252, 18/20, and 4/5 boundaries; top-1,000 ordering with deterministic `ts_code` tie-break; future-row append invariance; entry/exit VWAP alignment; per-stock invalid VWAP exclusion without dropping the group; 20-bin labels whose best observed return has the highest relevance.

- [ ] **Step 2: Run tests and verify failures**

Run: `python -m pytest tests/unit/data/test_universe.py tests/unit/data/test_labels.py tests/integration/test_stage1_artifacts.py -v`  
Expected: FAIL on missing universe and label functions.

- [ ] **Step 3: Implement weekly tables and exclusion-reason auditing**

Universe construction may compute feature-completeness from an injected boolean column so Stage 2 can rerun final eligibility after features exist. Labels must use scheduled market execution dates, not each stock's next observed row.

- [ ] **Step 4: Verify Stage 1 gate**

Run: `python -m pytest tests/unit/test_config.py tests/unit/test_contracts.py tests/unit/data tests/integration/test_panel_build.py tests/integration/test_stage1_artifacts.py -v`  
Expected: PASS; fixture artifacts have deterministic manifests and no future-append changes before the cutoff.

- [ ] **Step 5: Commit Stage 1**

```powershell
git add src/cvar_portfolio/data/universe.py src/cvar_portfolio/data/labels.py tests/unit/data tests/integration/test_stage1_artifacts.py
git commit -m "feat: build weekly universes and executable return labels"
```
