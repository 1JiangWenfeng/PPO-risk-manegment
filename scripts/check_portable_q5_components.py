"""小数组核验外部 Q5 包的数学与账本组件；不是行情回测或模型复现。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.bundle.resolve()))
    import numpy as np
    from q5risk.allocator import cvar
    from q5risk.execution import BondQuotes, replay_treasury
    from q5risk.metrics import performance
    from q5risk.model import q5_panel
    from q5risk.model_views91 import transform_day
    from q5risk.regime import scenario_weights

    results = []

    def check(name, fn):
        try:
            fn()
            results.append({"name": name, "status": "passed"})
        except Exception as exc:
            results.append({"name": name, "status": "failed", "error": repr(exc),
                            "traceback": traceback.format_exc()})

    check("等概率CVaR保留分数尾部", lambda: np.testing.assert_allclose(
        cvar(np.array([-.10, -.04, .02]), .5), .08, atol=1e-14))
    check("非等概率CVaR手算核对", lambda: np.testing.assert_allclose(
        cvar(np.array([-.10, -.04, .02]), .7, np.array([.2, .4, .4])), .08, atol=1e-14))

    def tie_check():
        _, weights = q5_panel(np.ones((2, 10)), np.array([0, 1]))
        np.testing.assert_allclose(weights, .1)
    check("Q5并列边界分配守恒", tie_check)

    def causal_check():
        values = np.random.default_rng(42).normal(size=(8, 10))
        rank, weights = q5_panel(values, np.arange(8))
        prefix_rank, prefix_weights = q5_panel(values[:5], np.arange(5))
        np.testing.assert_array_equal(rank[:5], prefix_rank)
        np.testing.assert_array_equal(weights[:5], prefix_weights)
    check("EMA与集合缓冲前缀不依赖未来", causal_check)

    def mask_check():
        values = np.ones((91, 10))
        values[0, 0] = np.nan
        eligible = np.array([True] * 9 + [False])
        tree, linear, mask = transform_day(values, eligible)
        assert tree.shape == linear.shape == mask.shape == (91, 10)
        assert not mask[0, 0] and not mask[:, -1].any()
        assert np.isnan(tree[:, -1]).all()
        np.testing.assert_array_equal(linear, 0.)
    check("91因子缺失掩码与零方差处理", mask_check)

    def ledger_check():
        close = np.array([[10.], [10.], [11.], [9.]])
        path = replay_treasury(np.array([[.5]]), np.array([.5]),
            np.array([20240102, 20240103, 20240104]), np.array([20240102]),
            BondQuotes(np.full(4, 100.), np.ones(3, dtype=bool)), close=close,
            high=close[1:] + 1., low=close[1:] - 1., volume=np.ones((3, 1)),
            amount=np.ones((3, 1)), pct_change=np.array([[0.], [10.], [-18.1818]]),
            initial_cash=1000., stock_cost=.001, bond_cost=.0005)
        np.testing.assert_allclose(path.nav_amount,
            path.stock_value + path.bond_value + path.cash + path.dividend_receivable, atol=1e-10)
        np.testing.assert_allclose(path.stock_pnl, [0., 50., -100.], atol=1e-10)
        np.testing.assert_allclose(path.nav_amount,
            1000. + (path.stock_pnl + path.bond_pnl + path.dividend_income - path.fee_amount).cumsum())
        assert (path.cash >= 0).all()
        assert path.fee_amount.iloc[0] > 0 and (path.fee_amount.iloc[1:] == 0).all()
    check("合成跨日股债现金账本与一次扣费", ledger_check)

    def conditional_check():
        probabilities = np.full((300, 3), 1/3)
        weights = scenario_weights(probabilities, 270, 252, .5, 4.)
        np.testing.assert_allclose(weights, 1/252, atol=1e-14)
        probabilities[271:] = np.array([1., 0., 0.])
        np.testing.assert_array_equal(weights, scenario_weights(probabilities, 270, 252, .5, 4.))
    check("条件情景权重归一且不读取未来状态", conditional_check)

    check("收益与初始净值回撤核对", lambda: np.testing.assert_allclose(
        [performance([-.1, 0.])["cumulative_return"], performance([-.1, 0.])["max_drawdown"]], [-.1, -.1]))

    def adapter_check():
        import pandas as pd
        from q5risk.__main__ import execution_quotes
        from replay_portable_q5_parquet import execution_quotes_from_parquet

        frame = pd.DataFrame({"trade_date": ["20240102", "20240102", "20240103", "20240103"],
                              "ts_code": ["A", "B", "A", "B"], "close": [10., 20., 11., np.nan],
                              "high": [11., 21., 12., 0.], "low": [9., 19., 10., 0.],
                              "volume": [100., 200., 110., 0.], "amt": [1000., 4000., 1210., 0.],
                              "pct_chg": [1., 2., 10., np.nan]})
        with TemporaryDirectory(prefix="q5-reader-check-", dir=args.output.parent) as folder:
            parquet, csv = Path(folder) / "quotes.parquet", Path(folder) / "quotes.csv"
            frame.to_parquet(parquet, index=False)
            frame.to_csv(csv, index=False)
            dates, codes = np.array([20240102, 20240103]), np.array(["A", "B"])
            expected = execution_quotes(csv, dates, codes)
            actual = execution_quotes_from_parquet(parquet, dates, codes)
            assert actual.keys() == expected.keys()
            for field in actual:
                np.testing.assert_array_equal(actual[field], expected[field])
            frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
            frame.to_parquet(parquet, index=False)
            try:
                execution_quotes_from_parquet(parquet, dates, codes)
            except ValueError:
                pass
            else:
                raise AssertionError("适配器未拒绝重复主键")
    check("Parquet成交读取与原CSV接口同值等价且拒绝重复主键", adapter_check)
    report = {"time": datetime.now().astimezone().isoformat(), "data": "synthetic_small_arrays",
              "bundle": str(args.bundle.resolve()), "checks": results,
              "passed": sum(r["status"] == "passed" for r in results), "total": len(results),
              "not_tested": ["模型权重加载与推理", "真实91因子生成", "Clarabel约束求解", "完整历史回放"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
