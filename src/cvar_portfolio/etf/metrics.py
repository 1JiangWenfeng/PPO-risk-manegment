"""ETF account return metrics; risk is measured as a daily loss."""

import math

import numpy as np


def _vector(values):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("expected a nonempty finite one-dimensional vector")
    return result


def daily_net_returns(initial_nav: float, nav: np.ndarray) -> np.ndarray:
    values = _vector(nav)
    if not np.isfinite(initial_nav) or initial_nav <= 0 or np.any(values[:-1] <= 0):
        raise ValueError("initial and preceding NAVs must be finite and positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = values / np.concatenate(([initial_nav], values[:-1])) - 1
    if not np.isfinite(result).all():
        raise ValueError("NAV ratios must be finite")
    return result


def cvar_loss(returns: np.ndarray, alpha: float = .95) -> float:
    values = _vector(returns)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    losses = np.sort(-values)[::-1]
    k = (1 - alpha) * len(losses)
    if k < 1:
        return float(losses[0])
    nearest = round(k)
    if abs(k - nearest) <= 1e-12 * max(1., k):
        k = float(nearest)
    whole = int(math.floor(k))
    fraction = k - whole
    # Weight first to avoid an unnecessary overflow in the sum.
    value = np.sum(losses[:whole] / k)
    if fraction:
        value += (fraction / k) * losses[whole]
    if not np.isfinite(value):
        raise ValueError("CVaR exceeds floating-point range")
    return float(value)


def sharpe(returns: np.ndarray) -> float | None:
    values = _vector(returns)
    if len(values) < 2:
        return None
    scale = float(np.max(np.abs(values)))
    if scale == 0:
        return None
    scaled = values / scale
    std = float(np.std(scaled, ddof=1))
    if std == 0:
        return None
    result = math.sqrt(252) * float(np.mean(scaled)) / std
    if not math.isfinite(result):
        raise ValueError("Sharpe exceeds floating-point range")
    return result


def summarize_returns(returns: np.ndarray, initial_nav: float) -> dict:
    values = _vector(returns)
    if not np.isfinite(initial_nav) or initial_nav <= 0:
        raise ValueError("initial NAV must be finite and positive")
    result = {"sharpe": sharpe(values), "cvar_loss": cvar_loss(values),
              "annualized_return": None, "max_drawdown": None,
              "geometric_status": "ok"}
    if np.any(values < -1):
        result["geometric_status"] = "negative_wealth"
        return result
    if np.any(values == -1):
        result["geometric_status"] = "ruin"
        result["max_drawdown"] = -1.0
        return result
    log_wealth = np.cumsum(np.log1p(values))
    log_path = np.concatenate(([0.], log_wealth))
    result["max_drawdown"] = float(np.min(np.expm1(log_path - np.maximum.accumulate(log_path))))
    annual_log = float(log_wealth[-1]) * 252 / len(values)
    if annual_log > math.log(np.finfo(float).max):
        result["geometric_status"] = "overflow"
        return result
    result["annualized_return"] = float(np.expm1(annual_log))
    return result


def direction(delta_sharpe: float | None, delta_cvar: float | None,
              eps_sharpe: float, eps_cvar: float) -> str:
    if any(not np.isfinite(eps) or eps < 0 for eps in (eps_sharpe, eps_cvar)):
        raise ValueError("tolerances must be finite and nonnegative")
    if any(value is not None and not np.isfinite(value) for value in (delta_sharpe, delta_cvar)):
        raise ValueError("deltas must be finite or None")
    if delta_sharpe is None or delta_cvar is None:
        return "undefined"
    s = 1 if delta_sharpe > eps_sharpe else -1 if delta_sharpe < -eps_sharpe else 0
    c = 1 if delta_cvar < -eps_cvar else -1 if delta_cvar > eps_cvar else 0
    if s == c == 1:
        return "improved"
    if s == c == -1:
        return "deteriorated"
    if s == c == 0:
        return "equal"
    return "tradeoff"
