"""Read-only development quote/calendar check. Never train or certify evidence.

Source provenance and PIT business evidence require separate review. A matching
calendar and successful parser are deliberately insufficient to grant admission.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from cvar_portfolio.etf.data import read_quotes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    artifact_root = (REPO / 'artifacts' / 'etf-ranking').resolve()
    if not output.is_relative_to(artifact_root) or output.is_relative_to(source):
        parser.error('output must be inside repository artifacts/etf-ranking and outside source')
    output.mkdir(parents=True, exist_ok=False)
    reference_path = REPO / 'configs/etf-calendar-development.references.json'
    refs = json.loads(reference_path.read_text(encoding='utf-8'))
    closed = set()
    for record in refs['records']:
        for start, end in record['closed_ranges']:
            current, last = date.fromisoformat(start), date.fromisoformat(end)
            while current <= last:
                closed.add(current)
                current += timedelta(days=1)
    current, last = date(2016, 1, 1), date(2023, 12, 31)
    expected = set()
    while current <= last:
        if current.weekday() < 5 and current not in closed:
            expected.add(current)
        current += timedelta(days=1)
    # Public adapter verifies every selected file before/after; it never reads
    # files past 2023. No labels, features, models or source writes are produced.
    panel = read_quotes(source, args.manifest, date(2016, 1, 1), last)
    observed = set(panel['trade_date'].to_list())
    names = panel['name_snapshot'].to_list()
    report = {
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'training_started': False,
        'certified': False,
        'source_manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'calendar_references_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'reader_sha256': hashlib.sha256((REPO / 'src/cvar_portfolio/etf/data.py').read_bytes()).hexdigest(),
        'development_rows': panel.height,
        'development_codes': panel['ts_code'].n_unique(),
        'development_dates': len(observed),
        'missing_display_names_retained': sum(n is None or n == '' for n in names),
        'year_rows': dict(sorted(Counter(str(d.year) for d in panel['trade_date'].to_list()).items())),
        'final_price_rows_read': 0,
        'calendar_scope': refs['scope'],
        'calendar_match': expected == observed,
        'calendar_expected_count': len(expected),
        'missing_observed_dates': sorted(str(d) for d in expected - observed),
        'unexpected_observed_dates': sorted(str(d) for d in observed - expected),
        'calendar_year_counts': dict(sorted(Counter(str(d.year) for d in expected).items())),
        'limitations': refs['limitations'],
        'remaining_evidence': [
            'ETF upstream provider/export lineage',
            'historical asset classification and tracked index intervals',
            'source-bound price/amount units and adjustment algorithm',
            'corporate actions and historical information availability',
            'separate account execution/state/cash-event evidence',
        ],
    }
    (output / 'readback.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'calendar-crosscheck.json').write_text(json.dumps({
        'dates': sorted(str(d) for d in expected),
        'status': 'independent_calendar_crosscheck_only',
        'scope': refs['scope'],
        'references': str(reference_path),
        'limitations': refs['limitations'],
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['calendar_match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
