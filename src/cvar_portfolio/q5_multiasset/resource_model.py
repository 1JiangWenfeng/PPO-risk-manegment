"""Phase-specific bounds for the equivalent disk-backed implementation.

All universe/date counts come from source indices or the complete prepared
calendar. No compression credit, truncated history, or reduced pool is used.
The run gate is repeated after preparation, using a conservative cumulative
union of every refreshed Q5 basket, including ties and retained old holdings.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .audit_stream import rectangular_days

GiB = 1024**3
MiB = 1024**2


def solver_storage_bound():
    """Explicit worst-case serialized QP evidence, separate from asset count.

    With 252 scenarios, x has 257 entries, rows <= 520+3*N and
    nnz(A) <= 1800+9*N; nnz(P) <= 9. Each of three phases retains
    two attempts plus top-level x/z. Only the certificate retains diagnostics;
    the journal binds its digest. Numeric payloads are uncompressed 8-byte
    floats/indices, nullable vectors allow a full extra byte per value. The
    nonfinite path table uses three int64 columns (pattern/attempt/element),
    including rows with fewer indices. No compression ratio is used.
    """
    variables, fixed_rows, fixed_nnz = 257, 520, 1800
    # CSC A/P data+indices+indptr, q and b.
    matrix_fixed = 2*fixed_nnz + (variables+1) + 2*9 + (variables+1) + variables + fixed_rows
    matrix_asset = 2*9 + 3
    # x/z/s and normalized Farkas z for each attempt; then top-level x/z.
    vector_fixed = 2*(variables+3*fixed_rows) + variables+fixed_rows
    vector_asset = 2*(3*3) + 3
    # Only raw x/z/s and top-level x/z can be nonfinite: a normalized
    # certificate is emitted only after finite z and finite nonzero norm.
    nonfinite_fixed = 2*(variables+2*fixed_rows) + variables+fixed_rows
    nonfinite_asset = 2*(2*3) + 3
    copies, phases = 1, 3
    # 128KiB/phase covers every descriptor, short JSON lists/scalars, path
    # patterns and failure strings; also covers the reference-only journal.
    # All-null vectors remain JSON null lists (5 bytes/value), below 9 bytes.
    fixed_raw = phases*(matrix_fixed*8 + vector_fixed*9 + nonfinite_fixed*24 + 131072)
    asset_raw = phases*(matrix_asset*8 + vector_asset*9 + nonfinite_asset*24)
    # Round upwards, never use compression of sparse/float JSON as credit.
    return dict(variables=variables, fixed_rows=fixed_rows, rows_per_asset=3,
                fixed_matrix_nonzeros=fixed_nnz, matrix_nonzeros_per_asset=9,
                phases=phases, attempts_per_phase=2, persisted_copies=copies,
                numeric_bytes=8, nullable_value_bytes=9, nonfinite_path_bytes=24,
                metadata_bytes_per_phase=131072, layout='q5-numeric-certificate-v1; uncompressed',
                fixed_raw_bytes=fixed_raw, asset_raw_bytes=asset_raw,
                fixed_bytes=((fixed_raw+MiB-1)//MiB)*MiB,
                asset_bytes=((asset_raw+1023)//1024)*1024)

# Whole-universe technical probes on the bound Windows/Python environment.
# Private commit is a conservative floor as well as native peak working set;
# a paged-out working set must never make the capacity estimate smaller.
PROFILE = dict(
    days=2611, stocks=5224, score_rows=2387, audit_fixture_score_rows=2371,
    core_peak_rss_bytes=2037456896, core_peak_private_bytes=3216007168,
    downstream_peak_rss_bytes=1523912704, downstream_peak_private_bytes=3810324480,
    core_evidence='artifacts/q5-stream-tech/full-measure-v7/result.json',
    core_evidence_sha256='f5f582a944478fc986d666bd08161fdddd3171633322bc8fe8b07700b24875ca',
    downstream_evidence='artifacts/q5-stream-tech/downstream-v1/result.json',
    downstream_evidence_sha256='d1697ad6a735bd37a4fde66e2465c8745d71269521280a7cf0624c7b21aeb835',
    generator_peak_rss_bytes=3503316992, generator_peak_private_bytes=4125777920,
    isolated_audit_rss_bytes=1554587648, isolated_audit_private_bytes=3258638336,
    combined_v3_private_bytes=5409366016,
    isolated_evidence='artifacts/q5-stock-bond-gold-evidence/research-process-measure-v1/measurement.json',
    isolated_evidence_sha256='f09714323c3f3237262e64a242e1116e4ed5d07cc5bf1cce83fe7ea6d4e7e170',
    scope='complete 5224-stock/2611-day/2387-score-day isolated generation and independent audit at eebda9b; all scientific inputs byte-equivalent to v3; no financial accounts')


def account_storage(root, cfg, dates, stocks):
    selected = dates[(dates >= int(cfg['start'].replace('-', ''))) &
                     (dates <= int(cfg['end'].replace('-', '')))]
    parsed = pd.to_datetime(dates.astype(str)).isocalendar()
    weeks = list(zip(parsed.year, parsed.week))
    weekly = {int(dates[i]) for i in range(len(dates))
              if i == len(dates)-1 or weeks[i] != weeks[i+1]}
    refresh = weekly | ({int(selected[0])} if len(selected) else set())
    schema = Path(root)/'inputs/schema.json'
    sizes = {}
    if schema.exists():
        import json
        codes = json.loads(schema.read_text(encoding='utf-8'))['stock_codes']
        if len(codes) != stocks:
            raise ValueError('resource stock axis differs from complete source')
        seen = np.zeros(len(codes), bool)
        for day, frame in rectangular_days(Path(root)/'inputs/scores.parquet', codes,
                                           columns=['date','code','q5_weight']):
            if day not in selected:
                continue
            if day in refresh:
                seen |= frame.q5_weight.to_numpy() > 0
            sizes[day] = int(seen.sum()) + 2
        if set(sizes) != set(map(int, selected)):
            raise ValueError('resource calendar lacks prepared Q5 days')
        basis = 'cumulative union of complete evaluation refresh baskets, plus treasury/gold'
    else:
        sizes = {int(day): stocks+2 for day in selected}
        basis = 'full source stock universe upper bound before scores exist'
    daily = sum(sizes.values())
    scheduled = sum(sizes[int(day)] for day in selected if int(day) in refresh)
    # Five weekly stock arms + one daily-correction stock arm. T/G have one
    # security, but are allowed three scenarios/day here. Previous-order
    # windows are no larger than the nondecreasing cumulative union bound.
    scenario_assets = 5*(daily+2*scheduled)+3*daily+6*len(selected)
    decision_assets = 5*scheduled+daily+2*len(selected)
    refresh_count = sum(int(day) in refresh for day in selected)
    decision_count = 5*refresh_count+3*len(selected)
    holding_assets = 6*daily+2*len(selected)
    account_days = 8*len(selected)
    # Versioned window descriptors reconstruct their exact 252-return matrix
    # from the single sealed numeric panel. No duplicate 252*N matrix in NPZ
    # or problem JSON; reserve metadata per asset and 40KiB fixed per window
    # (the descriptor string is UTF-32 inside NumPy's NPZ representation).
    # Solver fixed 252-scenario vectors cannot be charged only per asset.
    scenario_bytes = scenario_assets*128+len(selected)*24*40960
    solver = solver_storage_bound()
    solver_fixed = decision_count*solver['fixed_bytes']
    solver_assets = decision_assets*solver['asset_bytes']
    # Separate problem/target/order/fill copies, positions and daily tables.
    account_records = decision_assets*8192 + decision_count*32768 + holding_assets*512 + account_days*8192
    # R2 can append an order id each day; repeated event snapshots are O(D²).
    event_chains = 2*len(selected)**2*128
    # RebuiltHoldings stores units/weights/frozen order as disk JSON. Reserve
    # all eight accounts concurrently even though current audits are serial.
    audit_temporary = holding_assets*1024 + account_days*8192
    contribution_detail = holding_assets*128 + account_days*2048
    turnover_detail = decision_assets*256 + decision_count*4096
    detail_spool = contribution_detail+turnover_detail
    # Per-account JSON payloads, combined metrics/export, and atomic publish
    # may coexist. Include ALL three plus original detail spool; 256MiB per
    # report also reserves figures/tables/metadata, without compression credit.
    report_payload = detail_spool + account_days*16384 + 256*MiB
    report_disk_peak = detail_spool + 3*report_payload
    # Preserve the existing pipeline aggregate contract: journal_disk_bytes
    # includes retained evidence AND peak additional audit/report disk space.
    journal_bytes = (solver_fixed+solver_assets+account_records+event_chains+
                     audit_temporary+report_disk_peak)
    # Daily report cursors and lazy JSON details no longer retain historical
    # positions/orders. Include 16,384-row batches, per-stock dictionaries,
    # eight compact ledger views and matplotlib, without compression credit.
    report_peak = stocks*16384 + len(selected)*65536 + GiB//2
    return dict(evaluation_days=len(selected), holdings_union_asset_days=daily,
                maximum_union_assets=max(sizes.values(), default=0),
                scenario_asset_count=scenario_assets, decision_asset_count=decision_assets,
                potential_decision_count=decision_count, solver_storage_assumptions=solver,
                solver_fixed_disk_bytes=solver_fixed, solver_asset_disk_bytes=solver_assets,
                account_record_disk_bytes=account_records, event_chain_disk_bytes=event_chains,
                audit_temporary_disk_bytes=audit_temporary,
                contribution_detail_disk_bytes=contribution_detail,
                turnover_detail_disk_bytes=turnover_detail,
                report_payload_disk_bytes=report_payload,
                report_peak_disk_bytes=report_disk_peak,
                scenario_disk_bytes=scenario_bytes, journal_disk_bytes=journal_bytes,
                report_peak_bytes=report_peak, account_bound_basis=basis)


def stage_bounds(days, stocks, *, measured_peak, measured_cells):
    cells = days*stocks
    score_cells = cells  # Full history bound includes the warmup rows too.
    # Full-context market arrays are mapped; a single formula is retained.
    # Original core reset length remains 480 with 280 overlap (max 760).
    market = cells*8*8 + GiB//2
    extra_formula = cells*8*16
    core_formula = 24*min(days,760)*stocks*8 + 3*cells*8 + 16*60*stocks*8*4
    score_extension = score_cells*3*4
    analytic = max(extra_formula, core_formula) + score_extension + GiB//2
    measured = int(measured_peak*max(1., cells/measured_cells)) + score_extension
    inference = max(analytic, measured,
        int(max(PROFILE['generator_peak_rss_bytes'],PROFILE['generator_peak_private_bytes'])*max(1., cells/measured_cells)))
    audit = cells*8*5 + GiB//2
    # The audit starts after the generator's process has exited. Its complete
    # measured peak has no resident model DLLs; no old composite subtraction
    # is used to manufacture a smaller peak.
    downstream = max(PROFILE['isolated_audit_rss_bytes'], PROFILE['isolated_audit_private_bytes'])
    downstream = int(downstream*max(1., cells/measured_cells))
    # Immutable prepared arrays are copied only at their contract boundary;
    # factor/model data are released before account reconstruction and audit.
    account = cells*8*12 + GiB//2
    shared_disk = int(cells*8*(19+46+45+5) + min(days,760)*stocks*8*46 + days*(stocks+4)*256 + GiB)
    return dict(market_peak_bytes=market, inference_peak_bytes=inference,
                prepare_audit_peak_bytes=max(audit, downstream),
                independent_audit_peak_bytes=max(audit, downstream), account_peak_bytes=account,
                shared_disk_bytes=shared_disk, score_extension_bytes=score_extension)
