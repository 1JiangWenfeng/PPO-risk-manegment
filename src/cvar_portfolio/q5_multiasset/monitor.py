"""Daily CVaR episode state, distinct from independently recorded stock caps."""
from copy import deepcopy
import math

from .contracts import ResearchError


def observe_event(previous: dict | None, day: int, order_excess: float | None,
                  current_excess: float, tolerance: float) -> dict:
    """Keep one episode until current risk AND today's frozen check are clear.

    Excesses are signed CVaR minus budget in return units. None means no order
    check today, never missing current risk. Duration counts breach observations;
    resolved_date is the first subsequent compliant observation.
    """
    if (not math.isfinite(current_excess) or not math.isfinite(tolerance) or tolerance < 0
            or (order_excess is not None and not math.isfinite(order_excess))):
        raise ResearchError('RISK_EVENT', 'finite current risk and tolerance required')
    if previous and day <= previous['date']:
        raise ResearchError('RISK_EVENT', 'event observations must advance')
    breach = current_excess > tolerance or (order_excess is not None and order_excess > tolerance)
    continuing = bool(previous and previous['active'])
    event = deepcopy(previous) if continuing else {
        'event_id': f'cvar-{day}' if breach else None,
        'first_trigger_date': day if breach else None,
        'duration_days': 0, 'maximum_excess': 0., 'corrective_order_ids': [],
        'resolved_date': None,
    }
    event.update(schema_version=1, date=day, active=bool(breach),
                 triggered_today=bool(breach and not continuing),
                 order_excess=order_excess, current_excess=float(current_excess))
    if breach:
        event['duration_days'] += 1
    elif continuing:
        event['resolved_date'] = day
    if event['event_id']:
        event['maximum_excess'] = max(event['maximum_excess'], current_excess,
                                      order_excess if order_excess is not None else 0.)
    return event


def decision_reason(arm: str, weekly: bool, event: dict) -> str | None:
    if arm not in ('T', 'G', 'S', 'B0', 'B1', 'R0', 'R1', 'R2'):
        raise ResearchError('ACCOUNT_ARM', 'unknown account arm')
    risk = arm == 'R2' and event['active']
    if weekly and risk:
        return 'weekly_and_risk'
    if weekly:
        return 'weekly'
    return 'risk' if risk else None
