from datetime import date, datetime
from pathlib import Path
import json
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.protocol import (load_protocol, validate_protocol, account_ids, validate_table, TABLE_SCHEMAS)

CONFIG = Path('configs/etf-industry-rotation.json')

def test_valid_protocol_and_accounts():
    c = load_protocol(CONFIG)
    assert len(account_ids(c)) == len(set(account_ids(c))) == 6

@pytest.mark.parametrize('field', ['schema_version', 'strategy', 'source_root', 'source_manifest', 'source_manifest_sha256', 'history_observations', 'liquidity_days', 'min_amount_cny', 'momentum_days', 'volatility_ddof', 'max_industries', 'max_industry_weight', 'positive_momentum', 'index_deduplication', 'rebalance', 'execution', 'signal_time', 'initial_cash', 'unit_step', 'costs', 'cash_return', 'missing_policy', 'warmup_start', 'development', 'evaluation', 'accounts', 'data_certified', 'final_is_blind', 'promotion_allowed'])
def test_all_frozen_fields_rejected(field):
    c = load_protocol(CONFIG)
    c[field] = None
    with pytest.raises(ValueError): validate_protocol(c)

@pytest.mark.parametrize('patch', [{'strategy':'unknown'}, {'costs':['-0.001']}, {'cash_return':float('nan')}, {'history_observations':True}, {'data_certified':0}, {'extra':1}, {'initial_cash':1000000}])
def test_invalid_protocol(patch):
    c = load_protocol(CONFIG); c.update(patch)
    with pytest.raises(ValueError): validate_protocol(c)

def test_missing_field():
    c = load_protocol(CONFIG); del c['execution']
    with pytest.raises(ValueError): validate_protocol(c)

@pytest.mark.parametrize('name', ['quotes','admitted','evidence'])
def test_table_shape_and_types(name):
    schema = TABLE_SCHEMAS[name]
    frame = pl.DataFrame(schema=schema)
    validate_table(frame, name)
    with pytest.raises(ValueError): validate_table(frame.drop(frame.columns[0]), name)
    with pytest.raises(ValueError): validate_table(frame.with_columns(pl.lit(None).cast(pl.Int64).alias(frame.columns[0])), name)

def admitted():
    return pl.DataFrame({'trade_date':[date(2021,1,4)],'ts_code':['x'],'group_id':['g'],'asset_type':['industry'],'unit_price':[1.0],'amount_cny':[1e7],'quote_known_at':[datetime(2021,1,4,18)],'return_valid':[True],'observed':[True],'tradable':[True]}).with_columns(pl.col('quote_known_at').dt.replace_time_zone('Asia/Shanghai'))

def test_unique_and_finite_and_enums():
    f=admitted(); validate_table(f,'admitted')
    for bad in [pl.concat([f,f]),f.with_columns(pl.lit(float('nan')).alias('unit_price')),f.with_columns(pl.lit('unknown').alias('asset_type')),f.with_columns(pl.lit(None).cast(pl.String).alias('ts_code'))]:
        with pytest.raises(ValueError): validate_table(bad,'admitted')


def test_every_field_rejects_changed_values():
    c = load_protocol(CONFIG)
    for key, value in c.items():
        altered = dict(c)
        if isinstance(value, bool): altered[key] = not value
        elif isinstance(value, (int, float)): altered[key] = value + 1
        elif isinstance(value, str): altered[key] = value + "changed"
        else: altered[key] = value + ["changed"]
        with pytest.raises(ValueError): validate_protocol(altered)


def test_json_loader_rejects_duplicate_keys_and_infinity(tmp_path):
    for text in ['{"strategy":"industry_rotation_a","strategy":"unknown"}']:
        path = tmp_path / 'bad.json'; path.write_text(text, encoding='utf-8')
        with pytest.raises(ValueError): load_protocol(path)


def test_timezone_is_required():
    f = admitted().with_columns(pl.col('quote_known_at').dt.replace_time_zone(None))
    with pytest.raises(ValueError): validate_table(f, 'admitted')


def evidence():
    return pl.DataFrame({
        'kind':['classification'], 'ts_code':['*'],
        'effective_from':[date(2021,1,1)], 'effective_to':[date(2023,12,31)],
        'published_at':[datetime(2020,12,31,18)], 'collected_at':[datetime(2021,1,1,18)],
        'source':['manual'], 'sha256':['a'*64], 'status':['unverified'], 'payload':['{}']
    }).with_columns(pl.col('published_at','collected_at').dt.replace_time_zone('Asia/Shanghai'))


def test_evidence_unique_and_no_status_promotion():
    f = evidence(); validate_table(f, 'evidence')
    assert f['status'].to_list() == ['unverified']
    with pytest.raises(ValueError): validate_table(pl.concat([f,f]), 'evidence')
    for payload in ['not json', '{"number":NaN}']:
        with pytest.raises(ValueError):
            validate_table(f.with_columns(pl.lit(payload).alias('payload')), 'evidence')


def test_quotes_unique_keys():
    f=pl.DataFrame({'trade_date':[date(2021,1,4)],'ts_code':['x'],
        'close':[1.0],'adj_factor':[1.0],'amount_cny':[1e7],'volume_lots':[100.0],
        'source_path':['manual'],'source_sha256':['a'*64]})
    validate_table(f,'quotes')
    with pytest.raises(ValueError): validate_table(pl.concat([f,f]),'quotes')


def test_valid_protocol_with_infinity_is_rejected_by_finite_guard(tmp_path):
    config = load_protocol(CONFIG)
    config['min_amount_cny'] = float('inf')
    path = tmp_path/'infinity.json'
    path.write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match='non-finite JSON number'):
        load_protocol(path)
