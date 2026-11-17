import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from q5_execution.source_history import normalize_history, reconcile_history, load_unique_json


def payload():
    dates = pd.to_datetime(['2022-12-16', '2022-12-17', '2022-12-19', '2022-12-20'], utc=True)
    return {'CFZS_02': {str(d.value // 10**6): v for d, v in zip(dates, [100., 101., 102., 103.])},
            'dqcName': {'02': '1-3年'}, 'dqcList': ['02']}


def test_align_levels_before_returns_and_quarantine_future():
    history = normalize_history(payload())
    reference = pd.DataFrame({'date': [20221216, 20221219], 'close': [100., 102.]})
    accepted, aligned, future, report = reconcile_history(history, reference, [20221216, 20221219], 20221219)
    assert len(accepted) == 3 and len(future) == 1
    assert report['overlap_max_abs_difference'] == 0
    assert report['official_extra_dates_in_reference_range'] == [20221217]
    assert aligned['return'].iloc[1] == pytest.approx(.02)
    assert pd.isna(aligned['return'].iloc[0])
    assert not report['accepted_for_real_execution']


def test_timestamp_uses_china_date_not_utc_date():
    p = payload()
    stamp = pd.Timestamp('2022-12-15T16:00:00Z').value // 10**6
    p['CFZS_02'] = {str(stamp): 100.}
    assert normalize_history(p).date.tolist() == [20221216]


@pytest.mark.parametrize('kind', ['wrong_maturity', 'wrong_series', 'zero', 'nan', 'bool', 'duplicate_day', 'empty'])
def test_bad_source_is_rejected(kind):
    p = copy.deepcopy(payload())
    key = next(iter(p['CFZS_02']))
    if kind == 'wrong_maturity': p['dqcName']['02'] = '3-5年'
    elif kind == 'wrong_series': p['QJZS_02'] = p.pop('CFZS_02')
    elif kind == 'duplicate_day': p['CFZS_02'][str(int(key) + 1000)] = 100.
    elif kind == 'empty': p['CFZS_02'] = {}
    else: p['CFZS_02'][key] = {'zero': 0, 'nan': float('nan'), 'bool': True}[kind]
    with pytest.raises(ValueError): normalize_history(p)


@pytest.mark.parametrize('kind', ['mismatch', 'missing_reference', 'missing_calendar', 'duplicate_calendar', 'unsorted_calendar', 'empty_reference'])
def test_overlap_and_calendar_fail_closed(kind):
    history = normalize_history(payload())
    reference = pd.DataFrame({'date': [20221216, 20221219], 'close': [100., 102.]})
    calendar = [20221216, 20221219]
    if kind == 'mismatch': reference.loc[0, 'close'] = 100.001
    elif kind == 'missing_reference': reference.loc[0, 'date'] = 20221215
    elif kind == 'missing_calendar': calendar = [20221215, 20221219]
    elif kind == 'duplicate_calendar': calendar = [20221216, 20221216]
    elif kind == 'unsorted_calendar': calendar = list(reversed(calendar))
    else: reference = reference.iloc[:0]
    with pytest.raises(ValueError): reconcile_history(history, reference, calendar, 20221219)


def test_duplicate_json_keys_not_silently_overwritten(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text('{"same":1,"same":2}', encoding='utf8')
    with pytest.raises(ValueError, match='duplicate'): load_unique_json(path)


@pytest.mark.parametrize('tamper', [None, 'hash', 'query'])
def test_offline_import_preserves_source_and_checks_retrieval(tmp_path, tamper):
    spec = importlib.util.spec_from_file_location('source_audit', Path(__file__).resolve().parents[2] / 'scripts/audit_q5_source_history.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    index_id = '2c9081e50e8767dc010e879acb220021'
    base = 'https://yield.chinabond.com.cn/cbweb-mn/indices/'
    requests = []
    for name, body, endpoint in [
        ('government_wealth_1_3', payload(), f'singleIndexQueryResult?indexid={index_id}&qxlxt=02&zslxt=CFZS&zslxt1=CFZS'),
        ('official_tree', [{'id': index_id, 'name': '中债-国债总指数'}], 'queryTree?locale=zh_CN'),
    ]:
        path = tmp_path / (name + '.json')
        path.write_text(json.dumps(body), encoding='utf8')
        requests.append({'name': name, 'url': base + endpoint, 'status': 200,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    if tamper == 'hash': requests[0]['sha256'] = 'a' * 64
    if tamper == 'query': requests[0]['url'] = requests[0]['url'].replace('qxlxt=02', 'qxlxt=03')
    (tmp_path / 'official_query_requests.json').write_text(json.dumps(requests), encoding='utf8')
    reference = tmp_path / 'reference.csv'; calendar = tmp_path / 'calendar.csv'
    reference.write_text('date,close\n20221216,100\n20221219,102\n', encoding='utf8')
    calendar.write_text('observed_date\n20221216\n20221219\n', encoding='utf8')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    out = tmp_path / 'audit'
    if tamper:
        with pytest.raises(ValueError): module.run(tmp_path, reference, calendar, out)
        assert (out / 'failure.json').exists()
        assert not (out / 'summary.json').exists()
    else:
        result = module.run(tmp_path, reference, calendar, out)
        assert result['input_hashes_unchanged']
        assert (out / 'manifest.json').exists()
        with pytest.raises(FileExistsError): module.run(tmp_path, reference, calendar, out)
    assert before == {name: (tmp_path / name).read_bytes() for name in before}
