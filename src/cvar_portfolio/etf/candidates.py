"""Daily ETF candidate selection, independent from holdings and account state."""
from math import ceil, isfinite
import polars as pl
from .contracts import FEATURE_NAMES, InvalidData


def common_pool(features: pl.DataFrame, universe: pl.DataFrame) -> pl.DataFrame:
    """Return universe audit rows with explicit U, S and C membership flags.

    Universe must already contain the chosen representative for each index/day;
    collisions between audit fields are prefixed by their source. C requires the
    unfilled ret_20, and feature completeness is recalculated from raw values.
    """
    if not {'signal_date', 'ts_code', *FEATURE_NAMES} <= set(features.columns):
        raise InvalidData('feature schema missing required columns')
    if not {'trade_date', 'ts_code', 'index_id', 'eligible'} <= set(universe.columns):
        raise InvalidData('universe schema missing required columns')
    u = universe.rename({'trade_date': 'signal_date'})
    keys = ['signal_date', 'ts_code']
    if u.select(pl.any_horizontal(pl.col(keys).is_null()).any()).item() or features.select(pl.any_horizontal(pl.col(keys).is_null()).any()).item():
        raise InvalidData('null candidate key')
    if u.select(pl.struct(keys).is_duplicated().any()).item() or features.select(pl.struct(keys).is_duplicated().any()).item():
        raise InvalidData('duplicate candidate key')
    active = u.filter((pl.col('eligible') == True) & (pl.col('selected') == True) if 'selected' in u.columns else pl.col('eligible') == True)
    if active.filter(pl.col('index_id').is_null() | (pl.col('index_id') == '')).height or active.select(pl.struct(['signal_date','index_id']).is_duplicated().any()).item():
        raise InvalidData('universe must have one representative per index and date')
    collisions = (set(u.columns) & set(features.columns)) - set(keys)
    u = u.rename({c: 'universe_' + c for c in collisions})
    f = features.rename({c: 'feature_' + c for c in collisions})
    # Feature names are reserved for raw inputs; ambiguous input cannot be safely interpreted.
    if collisions & set(FEATURE_NAMES):
        raise InvalidData('universe collides with raw feature names')
    joined = u.join(f, on=keys, how='left')
    valid = [pl.col(n).cast(pl.Float64, strict=False).is_finite().fill_null(False).cast(pl.Int32) for n in FEATURE_NAMES]
    eligible = 'universe_eligible' if 'eligible' in collisions else 'eligible'
    selected = 'universe_selected' if 'selected' in collisions else 'selected'
    in_u = (pl.col(eligible) == True).fill_null(False)
    if selected in joined.columns:
        in_u = in_u & (pl.col(selected) == True).fill_null(False)
    return (joined.with_columns(pl.sum_horizontal(valid).alias('finite_feature_count'), in_u.alias('in_u'))
            .with_columns((pl.col('in_u') & (pl.col('finite_feature_count') >= 22)).alias('in_s'))
            .with_columns((pl.col('in_s') & pl.col('ret_20').cast(pl.Float64, strict=False).is_finite().fill_null(False)).alias('in_c')))


def select_candidates(scores: list[tuple[str, float]], previous: tuple[str, ...], rule: str, min_pool: int) -> dict:
    """Select a daily candidate set; caller owns and persists previous state."""
    if rule not in ('raw', 'buffered') or not isinstance(min_pool, int) or isinstance(min_pool, bool) or min_pool < 1:
        raise InvalidData('invalid candidate rule or minimum pool')
    codes = [code for code, _ in scores]
    if any(not isinstance(code, str) or not code for code in codes) or len(set(codes)) != len(codes):
        raise InvalidData('invalid or duplicate candidate code')
    try:
        finite = all(isfinite(float(score)) for _, score in scores)
    except (ValueError, TypeError, OverflowError):
        finite = False
    n = len(scores); k = ceil(.2 * n); h = ceil(.3 * n)
    out = dict(selected=(), valid=False, reason='', K=k, H=h, ranked=(), state_updated=False)
    if n < min_pool: out['reason'] = 'insufficient_pool'; return out
    if not finite: out['reason'] = 'nonfinite_score'; return out
    if len({float(score) for _, score in scores}) < 2: out['reason'] = 'constant_scores'; return out
    ranked = tuple(code for code, _ in sorted(scores, key=lambda x: (-float(x[1]), x[0])))
    if rule == 'buffered' and previous:
        keep = [code for code in ranked[:h] if code in previous][:k]
        chosen = keep + [code for code in ranked if code not in keep][:k-len(keep)]
    else:
        chosen = list(ranked[:k])
    out.update(selected=tuple(chosen), valid=True, reason='ok', ranked=ranked, state_updated=True)
    return out
