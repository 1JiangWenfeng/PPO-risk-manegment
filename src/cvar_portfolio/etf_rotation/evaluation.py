"""Account metrics: full period and calendar years share one continuous return path."""
import numpy as np
import polars as pl
from cvar_portfolio.etf.metrics import daily_net_returns, summarize_returns


def evaluate_account(ledger: pl.DataFrame, initial_cash: float, *, fills=None,
                     positions=None, diagnostics=None, complete=True) -> pl.DataFrame:
    """Optional tables are T08 output tables; missing diagnostics stay unavailable.

    Incomplete accounts yield a diagnostic row only, never a Sharpe/ranking.
    Turnover is gross two-sided notional divided by same-day post-trade NAV.
    """
    if not complete:
        return pl.DataFrame([dict(period='all', status='incomplete_account', ranking_eligible=False)])
    if ledger.is_empty() or not {'date', 'nav'} <= set(ledger.columns):
        raise ValueError('complete account requires dated NAV')
    rows=ledger.to_dicts(); days=[r['date'] for r in rows]
    if days != sorted(set(days)):
        raise ValueError('ledger dates must be sorted unique')
    nav=np.array([float(r['nav']) for r in rows])
    returns=daily_net_returns(float(initial_cash), nav)
    if np.any(nav <= 0):
        raise ValueError('account NAV must be positive')
    fill_rows=None if fills is None else fills.to_dicts()
    position_rows=None if positions is None else positions.to_dicts()
    diagnostic_rows=None if diagnostics is None else diagnostics.to_dicts()
    out=[]
    for period, indices in [('all',list(range(len(rows))))]+[(str(y),[i for i,d in enumerate(days) if d.year==y]) for y in sorted({d.year for d in days})]:
        sample=returns[indices]; selected={days[i] for i in indices}
        row=dict(period=period,status='complete',ranking_eligible=True,days=len(indices),
                 start_date=days[indices[0]],end_date=days[indices[-1]],
                 total_return=float(np.prod(1+sample)-1),
                 annualized_volatility=float(np.std(sample,ddof=1)*np.sqrt(252)) if len(sample)>1 else None)
        row.update(summarize_returns(sample,float(initial_cash)))
        fs=None if fill_rows is None else [f for f in fill_rows if f['date'] in selected and f['status']=='filled']
        row['fees']=None if fs is None else sum(float(f['fee']) for f in fs)
        nav_by_day=dict(zip(days,nav))
        row['annualized_turnover']=None if fs is None else sum(float(f['notional'])/nav_by_day[f['date']] for f in fs)*252/len(indices)
        for kind in ('equity','treasury','unclassified','cash'):
            key='actual_'+kind
            row['mean_'+kind+'_exposure']=float(np.mean([float(rows[i][key]) for i in indices])) if key in ledger.columns else None
            target='target_'+kind
            row['mean_abs_'+kind+'_deviation']=float(np.mean([abs(float(rows[i][key])-float(rows[i][target])) for i in indices])) if key in ledger.columns and target in ledger.columns else None
        if {'target_equity','target_treasury','target_unclassified','actual_cash'} <= set(ledger.columns):
            row['mean_abs_cash_deviation']=float(np.mean([abs(float(rows[i]['actual_cash'])-(1-sum(float(rows[i]['target_'+k]) for k in ('equity','treasury','unclassified')))) for i in indices]))
        row['mean_industry_count']=None if position_rows is None else float(np.mean([len({p['group_id'] for p in position_rows if p['date']==days[i] and p.get('asset_type')=='equity' and p.get('group_id') is not None}) for i in indices]))
        if position_rows is None:
            row['mean_stale_exposure']=None; row['proxy_switches']=None
        else:
            ps=[p for p in position_rows if p['date'] in selected]
            row['mean_stale_exposure']=sum(float(p['value'])/nav_by_day[p['date']] for p in ps if p['price_as_of']<p['date'])/len(indices)
            # Count observed transitions of actual held code sets within a group.
            previous={}; switches=0
            for day in days[:indices[-1]+1]:
                groups={}
                for p in position_rows:
                    if p['date']==day and p.get('asset_type')=='equity' and p.get('group_id') is not None:
                        groups.setdefault(p['group_id'],set()).add(p['ts_code'])
                for g,codes in groups.items():
                    if g in previous and previous[g]!=codes and day in selected:
                        switches+=1
                    previous[g]=codes
            row['proxy_switches']=switches
        row['execution_rejections']=None if diagnostic_rows is None else sum(d.get('reason')=='execution_rejected' and d.get('date') in selected for d in diagnostic_rows)
        out.append(row)
    return pl.DataFrame(out)
