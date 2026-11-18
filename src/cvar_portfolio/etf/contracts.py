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
