"""Independent fractional-tail CVaR and active-category inverse volatility."""
import numpy as np


def weighted_cvar(losses: np.ndarray, probabilities: np.ndarray, alpha: float = .95) -> float:
    """Average the worst 1-alpha probability mass, splitting its boundary atom."""
    loss, p = np.asarray(losses, float), np.asarray(probabilities, float)
    if loss.ndim != 1 or not loss.size or p.shape != loss.shape or not 0 < alpha < 1:
        raise ValueError('invalid risk shape or alpha')
    if not np.isfinite(loss).all() or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('invalid risk values')
    if not np.isclose(p.sum(), 1., rtol=0., atol=1e-12):
        raise ValueError('probability sum')
    order = np.argsort(-loss, kind='stable')
    mass = 1 - alpha
    tail = np.diff(np.minimum(np.r_[0., np.cumsum(p[order])], mass))
    return float(tail @ loss[order] / mass)


def inverse_vol(returns60: np.ndarray) -> np.ndarray:
    """Only enabled categories enter this 60-by-category sample (ddof=1)."""
    r = np.asarray(returns60, float)
    if r.ndim != 2 or r.shape[0] != 60 or not 1 <= r.shape[1] <= 3 or not np.isfinite(r).all():
        raise ValueError('inverse volatility requires 60 complete rows and 1-3 active categories')
    std = r.std(axis=0, ddof=1)
    if not np.isfinite(std).all() or (std <= 1e-8).any():
        raise ValueError('inverse volatility standard deviation must exceed 1e-8')
    weights = 1. / std
    return weights / weights.sum()
