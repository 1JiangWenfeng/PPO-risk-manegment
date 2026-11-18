"""Daily rank targets, equal-day weights and the sole stopping metric."""
import numpy as np
from scipy.stats import rankdata


def _finite(values):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError('expected a nonempty finite vector')
    return result


def _dates(values):
    result = np.asarray(values)
    if result.ndim != 1 or not len(result) or any(v is None or str(v) in ('NaT', 'nan', '') for v in result):
        raise ValueError('expected nonempty valid dates')
    return result


def relevance5(y: np.ndarray) -> np.ndarray:
    """One date/query only; tied returns receive identical average-rank levels."""
    values = _finite(y)
    return np.minimum(4, np.floor(5 * (rankdata(values, method='average') - 1) / len(values))).astype(np.int32)


def day_weights(dates: np.ndarray) -> np.ndarray:
    values = _dates(dates)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return len(values) / (len(counts) * counts[inverse]).astype(float)


def mean_rank_ic(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> tuple[float, dict]:
    """Equal-day zero-contribution stopping mean, distinct from standard IC.

    The evaluable set depends only on continuous labels. Constant predictions
    stay in that denominator; their standard Spearman coefficient is undefined.
    """
    prediction, target, date = _finite(pred), _finite(y), _dates(dates)
    if not (len(prediction) == len(target) == len(date)):
        raise ValueError('prediction, target and date lengths differ')
    contributions, standard = [], []
    excluded, undefined = [], []
    daily = {}
    for day in np.unique(date):
        mask = date == day
        labels = target[mask]
        key = str(day)
        if len(labels) < 2 or np.ptp(labels) == 0:
            excluded.append(key)
            continue
        scores = prediction[mask]
        if np.ptp(scores) == 0:
            contributions.append(0.)
            undefined.append(key)
            daily[key] = None
        else:
            ic = float(np.corrcoef(rankdata(scores, method='average'), rankdata(labels, method='average'))[0, 1])
            contributions.append(ic)
            standard.append(ic)
            daily[key] = ic
    if not contributions:
        raise ValueError('no evaluable continuous-label dates')
    result = float(np.mean(contributions))
    return result, {'evaluable_days': len(contributions), 'constant_prediction_days': len(undefined),
                    'standard_ic_undefined_days': undefined, 'label_constant_days': excluded,
                    'standard_mean_rank_ic': float(np.mean(standard)) if standard else None,
                    'zero_contribution_mean_rank_ic': result, 'daily_standard_rank_ic': daily}
