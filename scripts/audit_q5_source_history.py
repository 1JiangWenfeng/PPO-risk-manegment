"""从已留存的官方响应只读构造国债历史候选；不联网、不改冻结复现包。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback
from urllib.parse import urlsplit, parse_qs

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from q5_execution.source_history import load_unique_json, normalize_history, reconcile_history


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def run(source_dir, reference, calendar, out):
    out.mkdir(parents=True, exist_ok=False)
    paths = [source_dir / name for name in ('government_wealth_1_3.json', 'official_tree.json', 'official_query_requests.json')]
    paths += [reference, calendar]
    before = {str(path.resolve()): digest(path) for path in paths}
    dump(out / 'inputs.json', before)
    try:
        requests = load_unique_json(paths[2])
        index_id = '2c9081e50e8767dc010e879acb220021'
        for name, path, endpoint in [('official_tree', paths[1], '/cbweb-mn/indices/queryTree'),
                                     ('government_wealth_1_3', paths[0], '/cbweb-mn/indices/singleIndexQueryResult')]:
            records = [r for r in requests if r['name'] == name]
            if len(records) != 1:
                raise ValueError('ambiguous retrieval record')
            r = records[0]; url = urlsplit(r['url'])
            if url.scheme != 'https' or url.netloc != 'yield.chinabond.com.cn' or url.path != endpoint:
                raise ValueError('unexpected official endpoint')
            if r['status'] != 200 or r['sha256'] != digest(path):
                raise ValueError('retrieval hash/status mismatch')
            if name == 'government_wealth_1_3':
                query = parse_qs(url.query)
                expected = {'indexid': index_id, 'qxlxt': '02', 'zslxt': 'CFZS', 'zslxt1': 'CFZS'}
                if any(query.get(key) != [value] for key, value in expected.items()):
                    raise ValueError('index/maturity/wealth request mismatch')
        tree = load_unique_json(paths[1])
        matches = [node for node in tree if node.get('id') == index_id]
        if len(matches) != 1 or matches[0]['name'] != '中债-国债总指数':
            raise ValueError('official catalogue identity mismatch')
        history = normalize_history(load_unique_json(paths[0]))
        ref = pd.read_csv(reference)
        dates = pd.read_csv(calendar)['observed_date'].tolist()
        accepted, aligned, future, report = reconcile_history(history, ref, dates, 20260930)
        accepted.to_csv(out / 'treasury_official_through_20260930.csv', index=False)
        aligned.to_csv(out / 'treasury_aligned_stock_observed_dates.csv', index=False)
        future.to_csv(out / 'quarantined_after_20260930.csv', index=False)
        report.update(index_id=index_id, local_reference_code='CBA00621', series='CFZS_02',
                      created_at_utc=datetime.now(timezone.utc).isoformat(), input_hashes=before)
        after = {str(path.resolve()): digest(path) for path in paths}
        if before != after:
            raise ValueError('input changed during audit')
        report['input_hashes_unchanged'] = True
        dump(out / 'summary.json', report)
        dump(out / 'manifest.json', {p.name: digest(p) for p in out.iterdir() if p.is_file()})
        return report
    except Exception:
        dump(out / 'failure.json', {'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--calendar', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.source_dir, args.reference, args.calendar, args.out), ensure_ascii=False, indent=2))
