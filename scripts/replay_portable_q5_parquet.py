"""只适配冻结包的成交文件读取；策略与权重保持包内实现。"""
import argparse
import json
from pathlib import Path
import sys


def execution_quotes_from_parquet(path, dates, codes):
    import numpy as np
    import polars as pl

    fields = ("close", "high", "low", "volume", "amt", "pct_chg")
    shape = (len(dates), len(codes))
    seen = np.zeros(shape, dtype=bool)
    quotes = {field: np.full(shape, np.nan) for field in fields}
    scan = pl.scan_parquet(path).with_columns(pl.col("trade_date").cast(pl.Int64))
    for start in range(0, len(dates), 40):
        stop = min(start + 40, len(dates))
        slab = (scan.filter(pl.col("trade_date").is_between(int(dates[start]), int(dates[stop - 1])))
                .select("trade_date", "ts_code", *fields).collect(engine="streaming"))
        day = slab["trade_date"].to_numpy()
        code = slab["ts_code"].to_numpy()
        i, j = np.searchsorted(dates, day), np.searchsorted(codes, code)
        if (np.any(i >= len(dates)) or np.any(j >= len(codes))
                or not np.array_equal(dates[i], day) or not np.array_equal(codes[j], code)
                or seen[i, j].any() or np.unique(i * len(codes) + j).size != len(i)):
            raise ValueError("成交报价包含未知日期、代码或重复行")
        seen[i, j] = True
        for field in fields:
            quotes[field][i, j] = slab[field].to_numpy()
    if not seen.any(axis=1).all():
        raise ValueError("成交报价缺失交易日")
    result = {name: quotes[name][1:] for name in ("high", "low", "volume")}
    return dict(result, close=quotes["close"], amount=quotes["amt"][1:], pct_change=quotes["pct_chg"][1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    for name in ("stocks", "quotes", "benchmark", "treasury", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", choices=("ensemble", "mlp"), default="ensemble")
    args = parser.parse_args()
    if args.stocks.resolve() != args.quotes.resolve() or args.quotes.suffix.lower() != ".parquet":
        parser.error("此入口仅支持同一Parquet用于因子与成交报价")
    sys.path.insert(0, str(args.bundle.resolve()))
    from q5risk import __main__ as upstream
    upstream.verify()
    upstream.execution_quotes = execution_quotes_from_parquet
    args.strict = False
    result = upstream.run(args)
    result["reproduction_mode"] = "local_parquet_quotes"
    result["strict_original_csv_reproduction"] = False
    result["note"] = "使用原包冻结参数与权重；成交来自Parquet，原始CSV缺失，未证明CSV浮点数值等价。"
    (args.output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
