"""冻结研究协议及Polars表契约；契约通过不代表业务证据认证。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl

_FROZEN = {'schema_version': 1,
 'strategy': 'industry_rotation_a',
 'source_root': 'E:/AI+风险管理/数据/ETF数据',
 'source_manifest': 'artifacts/etf-audit/20261117-v2/source_manifest.csv',
 'source_manifest_sha256': 'fa47d9ef70e5acae2cfd116e0c064fac20eb468499c9e54f500d33b8e8b1e35f',
 'history_observations': 252,
 'liquidity_days': 20,
 'min_amount_cny': 10000000,
 'momentum_days': 60,
 'volatility_ddof': 1,
 'max_industries': 3,
 'max_industry_weight': 0.5,
 'positive_momentum': True,
 'index_deduplication': False,
 'rebalance': 'last_published_market_day_of_week',
 'execution': 'next_market_close_fixed_units',
 'signal_time': '18:00:00+08:00',
 'initial_cash': '1000000',
 'unit_step': '0.00000001',
 'costs': ['0.0005', '0.001'],
 'cash_return': 0,
 'missing_policy': 'past_quote_valuation_no_trade_no_signal_fill',
 'warmup_start': '2016-01-04',
 'development': ['2021-01-01', '2023-12-31'],
 'evaluation': ['2024-01-01', '2026-09-30'],
 'accounts': ['rotation', 'all_industries', 'treasury_hold'],
 'data_certified': False,
 'final_is_blind': False,
 'promotion_allowed': False}

_TIME = pl.Datetime("us", "Asia/Shanghai")
TABLE_SCHEMAS = {
    "quotes": {"trade_date": pl.Date, "ts_code": pl.String,
               "close": pl.Float64, "adj_factor": pl.Float64,
               "amount_cny": pl.Float64, "volume_lots": pl.Float64,
               "source_path": pl.String, "source_sha256": pl.String},
    "admitted": {"trade_date": pl.Date, "ts_code": pl.String,
                 "group_id": pl.String, "asset_type": pl.String,
                 "unit_price": pl.Float64, "amount_cny": pl.Float64,
                 "quote_known_at": _TIME, "return_valid": pl.Boolean,
                 "observed": pl.Boolean, "tradable": pl.Boolean},
    "evidence": {"kind": pl.String, "ts_code": pl.String,
                 "effective_from": pl.Date, "effective_to": pl.Date,
                 "published_at": _TIME, "collected_at": _TIME,
                 "source": pl.String, "sha256": pl.String,
                 "status": pl.String, "payload": pl.String},
}


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


def _same_type_and_value(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _same_type_and_value(a, b) for a, b in zip(value, expected))
    return value == expected


def validate_protocol(config: dict) -> None:
    """完整字段、显式类型与已批准设计值必须一致。"""
    if not isinstance(config, dict):
        raise ValueError("protocol must be a JSON object")
    _finite(config)
    if config.keys() != _FROZEN.keys():
        raise ValueError("protocol field set differs from frozen contract")
    for key, expected in _FROZEN.items():
        if not _same_type_and_value(config[key], expected):
            raise ValueError(f"frozen protocol field differs: {key}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_protocol(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    validate_protocol(config)
    return config


def account_ids(config: dict) -> list[str]:
    """每段3策略×2成本；十进制成本原文保留，ID确定且唯一。"""
    validate_protocol(config)
    return [f"{account}__cost_{cost}" for account in config["accounts"]
            for cost in config["costs"]]


def validate_table(frame: pl.DataFrame, table: str) -> None:
    """校验必需列、精确类型、有限数值和身份键；允许后续诊断扩展列。

    evidence.payload为JSON文本；未核实状态原样保留，不自动提升认证。
    空表可通过结构校验，后续结果接口仍须显式给出valid/reason。
    """
    if table not in TABLE_SCHEMAS or not isinstance(frame, pl.DataFrame):
        raise ValueError("unknown table contract or non-Polars table")
    schema = TABLE_SCHEMAS[table]
    for column, dtype in schema.items():
        if column not in frame.columns or frame.schema[column] != dtype:
            raise ValueError(f"{table}.{column}: required dtype {dtype}")
    keys = (["trade_date", "ts_code"] if table != "evidence" else
            ["kind", "ts_code", "effective_from", "effective_to", "published_at", "sha256"])
    if any(frame[column].null_count() for column in keys):
        raise ValueError(f"{table}: null identity key")
    if frame.select(keys).is_duplicated().any():
        raise ValueError(f"{table}: duplicate identity key")
    for column, dtype in schema.items():
        if dtype == pl.Float64:
            if frame.select((pl.col(column).is_not_null() & ~pl.col(column).is_finite()).any()).item():
                raise ValueError(f"{table}.{column}: non-finite value")
    if table == "admitted":
        if frame.filter(~pl.col("asset_type").is_in(["industry", "treasury"]) | pl.col("asset_type").is_null()).height:
            raise ValueError("admitted: unknown asset_type")
    if table == "evidence":
        for payload in frame["payload"].drop_nulls():
            try:
                value = json.loads(payload, object_pairs_hook=_unique_object)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError("evidence: payload must be JSON text") from exc
            _finite(value)
