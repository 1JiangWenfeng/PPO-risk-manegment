"""Shared, explicit failures for ETF research stages."""

class EtfError(ValueError):
    """Base ETF contract failure."""

class ProtocolPending(EtfError):
    """A required protocol decision or execution switch is not approved."""

class EvidenceMissing(EtfError):
    """Required historical business evidence is missing."""

class InvalidData(EtfError):
    """Data or configuration violates its declared schema."""

class IncompleteAccount(EtfError):
    """The continuous account cannot be independently reconciled."""

FEATURE_NAMES = (
    'ret_1', 'ret_5', 'ret_10', 'ret_20', 'ret_60',
    'ma_gap_5', 'ma_gap_20', 'ma_gap_60', 'vol_20', 'vol_60',
    'downside_20', 'downside_60', 'mdd_20', 'mdd_60',
    'range_mean_5', 'range_mean_20', 'close_position', 'log_amt_20',
    'amt_ratio_5_20', 'amt_ratio_20_60', 'amt_today_ratio_20', 'illiq_20',
    'ret_rank_20', 'ret_rank_60',
)
