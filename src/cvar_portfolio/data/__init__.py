"""Read-only data layer for the CVaR portfolio research pipeline.

Modules:

* :mod:`cvar_portfolio.data.audit` -- source audit report (contract + pathologies);
* :mod:`cvar_portfolio.data.calendar` -- ISO-week trading calendar and signals;
* :mod:`cvar_portfolio.data.panel` -- normalized, sorted daily panel artifact.

Nothing in this package may write to the raw parquet; every artifact goes
through :mod:`cvar_portfolio.paths` and carries an
:class:`cvar_portfolio.contracts.ArtifactManifest`.
"""

from __future__ import annotations

from .audit import DataAuditReport, audit_source
from .calendar import build_trading_calendar
from .panel import build_daily_panel

__all__ = [
    "DataAuditReport",
    "audit_source",
    "build_daily_panel",
    "build_trading_calendar",
]
