"""日末审计与下一常规调仓时点纠偏；不豁免周频/换手，不允许同收盘补单。"""
from dataclasses import dataclass, field
import math


@dataclass
class RepairController:
    allowed_sessions: tuple[int,...]
    tolerance: float = 2e-6
    state: str = 'clear'
    due: int | None = None
    opened_session: int | None = None
    resolved_session: int | None = None
    incident_budget: float | None = None
    last_session: int | None = None
    events: list = field(default_factory=list)

    def __post_init__(self):
        if tuple(sorted(set(self.allowed_sessions)))!=self.allowed_sessions:
            raise ValueError('invalid execution calendar')
        if not math.isfinite(self.tolerance) or self.tolerance<0:
            raise ValueError('invalid tolerance')

    def _next(self, session):
        return next((x for x in self.allowed_sessions if x>session),None)

    def observe(self, session, cvar, budget):
        if not math.isfinite(cvar) or not math.isfinite(budget) or budget<0:
            raise ValueError('invalid risk observation')
        if self.last_session is not None and session<=self.last_session:
            raise ValueError('daily close observations must advance')
        active=self.state in ('pending','blocked','pending_execution')
        recovered_now=False
        if active and abs(budget-self.incident_budget)>1e-12:
            raise ValueError('cannot change incident budget 预算 to erase a breach')
        self.last_session=session
        if cvar>budget+self.tolerance:
            if not active:
                self.opened_session=session
                self.resolved_session=None
                self.incident_budget=budget
                self.due=self._next(session)
            elif self.due is not None and self.due<=session:
                self.due=self._next(session)
            self.state='pending' if self.due is not None else 'blocked'
        elif active:
            self.state='resolved'
            self.resolved_session=session
            self.due=None
            recovered_now=True
        duration_end=self.resolved_session if self.state=='resolved' else session
        self.events.append(dict(session=session,cvar=cvar,budget=budget,state=self.state,due=self.due,
                                recovered_now=recovered_now,
                                active_days=0 if self.opened_session is None else duration_end-self.opened_session))

    def can_execute(self, session):
        return self.state in ('pending','pending_execution') and session==self.due and session>self.opened_session

    def mark_blocked(self, session, reason):
        if self.state not in ('pending','pending_execution','blocked') or session!=self.due:
            raise ValueError('no scheduled correction to block')
        self.state='blocked'
        self.events.append(dict(session=session,state='blocked',reason=str(reason)))
        self.due=self._next(session)

    def prepare(self, book, known, target, risk, equity_cap, single_cap, *, turnover_cap=.5):
        from .engine import plan_orders
        if self.state not in ('pending','blocked') or self.due is None or book.session>=self.due:
            raise ValueError('no later correction slot')
        if self.last_session!=book.session or abs(risk.budget-self.incident_budget)>1e-12:
            raise ValueError('correction book/budget must match latest audit')
        plan=plan_orders(book,known,target,risk,equity_cap,single_cap,self.due,turnover_cap=turnover_cap)
        # 即使不可达也保留诊断；只有真实成交后复核才能关闭事件。
        self.state='pending_execution' if plan.status!='constraints_infeasible' else 'blocked'
        self.events.append(dict(session=book.session,state=self.state,plan_status=plan.status,execution=self.due))
        return plan
