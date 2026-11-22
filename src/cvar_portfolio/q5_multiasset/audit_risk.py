"""Independent disk-only scenario, optimization-certificate and event audit.

All calculations here use persisted inputs; none call the production risk,
allocation, solver, execution or monitoring implementations.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import sparse

from .audit_inputs import (PROBS,require,close,read_json,lines,manifest,contained,
                           checked_call,verify_scores,verify_states,fingerprint,evidence_kind)
from .audit_accounts import reconstruct,verify_dict,scalar_text
from .window_reader import WindowStoreReader
from .certificate_storage import CertificateReader

ACTIVE={'T':(False,True,False),'G':(False,False,True),'S':(True,False,False),
        'B0':(True,True,False),'B1':(True,True,False),'R0':(True,True,True),
        'R1':(True,True,True),'R2':(True,True,True)}


def independent_tail(losses, probabilities, alpha=.95):
    loss=np.asarray(losses,float);p=np.asarray(probabilities,float)
    require(loss.ndim==1 and len(loss)>0 and p.shape==loss.shape and 0<alpha<1,'tail shape')
    require(np.isfinite(loss).all() and np.isfinite(p).all() and (p>=0).all(),'tail domain')
    close(p.sum(),1.,'tail probability sum',atol=1e-12)
    remaining=1-alpha;value=0.
    for i in sorted(range(len(loss)),key=lambda j:(-loss[j],j)):
        amount=min(remaining,p[i]);value+=amount*loss[i];remaining-=amount
        if remaining<=1e-15:break
    require(remaining<=1e-12,'insufficient tail probability')
    return float(value/(1-alpha))


def probability(data,day):
    dates=data['dates'];i=int(np.searchsorted(dates,day))
    require(i>=252 and i<len(dates) and dates[i]==day,'risk endpoint absent or insufficient')
    states=data['tables']['states.parquet'].set_index('date')
    p=states.reindex(dates[i-252:i+1])[PROBS].to_numpy()
    require(np.isfinite(p).all() and (p>=0).all(),'risk states missing')
    close(p.sum(axis=1),np.ones(253),'state probability sums',atol=1e-12)
    conditional=np.zeros(252)
    for j in range(3):
        conditional+=(p[:-1,j]+1/252)/(np.sum(p[:-1,j])+1)*p[-1,j]
    deviation=conditional-1/252
    mix=.5
    if deviation.max()>0:mix=min(mix,(3/252)/deviation.max())
    result=np.full(252,1/252)+mix*deviation
    require(result.min()>=.5/252-1e-12 and result.max()<=4/252+1e-12,'conditional mixture bounds')
    close(result.sum(),1.,'conditional mixture sum',atol=1e-12)
    return result


def window(data,day,codes):
    ds=data['dates'];i=int(np.searchsorted(ds,day))
    require(i>=252 and i<len(ds) and ds[i]==day,'252-return window date')
    require(len(codes)==len(set(codes)) and list(codes)==sorted(codes),'risk code axis')
    columns=[data['codes'].index(c) for c in codes]
    prices=data['prices'][np.ix_(range(i-252,i+1),columns)]
    require(np.isfinite(prices).all() and (prices>0).all(),'risk history not complete')
    return ds[i-252:i],ds[i-251:i+1],prices[1:]/prices[:-1]-1,probability(data,day)


def load_window(path,data,day,codes=None):
    reader=data.setdefault('_window_store_reader',WindowStoreReader(data['root']))
    s=reader.snapshot(path)
    got=list(map(str,s['codes']))
    if codes is not None:require(got==list(codes),'risk code membership '+str(path))
    start,end,r,p=window(data,day,got)
    close(s['start_dates'],start,'scenario interval starts')
    close(s['end_dates'],end,'scenario interval ends')
    close(s['returns'],r,'independent price-derived scenarios',atol=2e-14)
    close(s['probabilities'],p,'independent conditional probabilities',atol=2e-14)
    return s


def calibration(data,cfg):
    root=data['root'];points=pd.read_csv(root/'calibration/points.csv',float_precision='round_trip')
    evidence=read_json(root/'calibration/budget.json')
    start,end=[int(cfg[k].replace('-','')) for k in ('calibration_start','calibration_end')]
    dates=data['dates'];prefix=dates[dates<=end];schedule=prefix[prefix>=start]
    weeks=pd.to_datetime(schedule.astype(str)).isocalendar();keys=list(zip(weeks.year,weeks.week))
    expected=[int(d) for i,d in enumerate(schedule) if i==len(schedule)-1 or keys[i]!=keys[i+1]]
    require(points.date.tolist()==expected,'all scheduled calibration dates required')
    codes=['510300.SH','511010.SH','518880.SH'];firsts=[]
    for c in codes:
        price=data['prices'][:len(prefix),data['codes'].index(c)]
        valid=np.isfinite(price)&(price>0);require(valid.any(),'calibration ETF missing')
        first=np.flatnonzero(valid)[0];require(valid[first:].all(),'internal calibration gap')
        firsts.append(int(first))
    ready=max(firsts)+252;values=[];scenarios=[];point_records=[]
    for row in points.itertuples(index=False):
        i=int(np.searchsorted(dates,row.date))
        qualified=i>=ready
        if not qualified:
            require(row.status=='warmup' and row.reason=='insufficient_leading_etf_history' and
                    pd.isna(row.cvar) and pd.isna(row.scenario_ref) and row.scenario_count==0,'calibration warmup')
        else:
            require(row.status=='qualified' and row.reason=='complete_252_intervals' and row.scenario_count==252,'calibration qualification')
            require(row.scenario_ref==f'calibration/scenarios/{row.date}.npz','calibration reference')
            s=load_window(contained(root,row.scenario_ref),data,int(row.date),codes)
            value=independent_tail(-s['returns'].mean(axis=1),s['probabilities'],cfg['alpha'])
            close(row.cvar,value,'calibration point CVaR',atol=2e-14);values.append(value)
            scenarios.append(dict(schema_version='1.0',date=int(row.date),codes=codes,
                start_dates=s['start_dates'].tolist(),end_dates=s['end_dates'].tolist(),
                returns=s['returns'].tolist(),probabilities=s['probabilities'].tolist()))
        point_records.append({k:None if pd.isna(v) else v for k,v in row._asdict().items()})
    require(values and np.median(values)>0,'calibration positive median')
    budget=float(np.median(values))
    close(evidence['budget'],budget,'fixed median budget',atol=2e-14)
    require(evidence['statistic']=='median' and evidence['quantile_method']=='linear' and
            evidence['multiplier']==1 and evidence['codes']==codes,'calibration protocol')
    close(evidence['weights'],[1/3]*3,'calibration equal thirds')
    require(evidence['date_start']==start and evidence['date_end']==end and evidence['alpha']==.95
            and evidence['risk_window']==252 and evidence['qualified_points']==len(values)
            and evidence['scheduled_points']==len(expected),'calibration protocol counts')
    require(evidence['scenario_sha256']==fingerprint(scenarios),'calibration scenario calculation identity')
    # CSV empty scenario_ref is serialized as an empty string by the producer.
    for row in point_records:
        if row['scenario_ref'] is None:row['scenario_ref']=''
    require(evidence['points_sha256']==fingerprint(point_records),'calibration points calculation identity')
    require(all(k in cfg['sources'] and v==cfg['sources'][k]['sha256']
                for k,v in evidence['source_sha256'].items()) and bool(evidence['source_sha256']),
            'calibration source identity')
    # Preserve the frozen bit pattern after an independent scalar-tail/median
    # comparison; scalar and vectorized summation can differ by a final ULP.
    return float(evidence['budget'])


def economic_problem(data,day,state,q,base,active,arm,budget,codes):
    prices={c:data['prices'][np.searchsorted(data['dates'],day),data['codes'].index(c)] for c in codes}
    flags=data['quotes'].loc[day];treasury='CBA00621' if arm=='B0' else '511010.SH'
    require(('511010.SH' if arm=='B0' else 'CBA00621') not in codes and '510300.SH' not in codes,'forbidden account instrument')
    mapping=np.zeros((len(codes),3));fixed=np.zeros(len(codes));lower=np.zeros(len(codes));upper=np.ones(len(codes))
    for i,c in enumerate(codes):
        if c in q:mapping[i,0]=q[c]
        elif c==treasury and active[1]:mapping[i,1]=1
        elif c=='518880.SH' and active[2]:mapping[i,2]=1
        weight=state['weights'].get(c,0)
        if mapping[i].any():
            if not flags.loc[c,'can_sell']:lower[i]=weight
            if not flags.loc[c,'can_buy']:upper[i]=weight
        else:
            fixed[i]=weight if not flags.loc[c,'can_sell'] else 0
            lower[i]=upper[i]=fixed[i]
    _,_,r,p=window(data,day,codes)
    s=data['tables']['states.parquet'].set_index('date').loc[day]
    return dict(codes=list(codes),classes=[data['classes'][c] for c in codes],base=np.asarray(base),
        mapping=mapping,fixed=fixed,lower=lower,upper=upper,scenarios=r,probabilities=p,
        equity_cap=float(s.hybrid_stock),single_cap=float(s.single_cap),
        budget=budget if arm in ('R1','R2') else None,active_categories=list(active))


def matrix_model(problem,phase,bound):
    """Build the economics as affine inequality pairs, independently of Clarabel."""
    m=problem['mapping'];fixed=problem['fixed'];n=4 if problem['budget'] is None else 257
    categories=np.array([[c==kind for c in problem['classes']] for kind in ('stock','treasury','gold')],float)
    d=categories@m;offset=categories@fixed-problem['base']
    P=np.zeros((n,n));q=np.zeros(n)
    if phase=='min_cash':q[3]=1.
    else:P[:3,:3]=2*(d.T@d);q[:3]=2*(d.T@offset)
    eq=[];eb=[];inequalities=[];bounds=[]
    def row(values,rhs,equality=False):
        full=np.zeros(n)
        for j,v in values.items():full[j]=v
        (eq if equality else inequalities).append(full)
        (eb if equality else bounds).append(rhs)
    row({**dict(enumerate(m.sum(axis=0))),3:1},1-fixed.sum(),True)
    if phase=='full':row({3:1},0,True)
    for j,enabled in enumerate(problem['active_categories']):
        if not enabled:row({j:1},0,True)
    for j in range(4):row({j:-1},0)
    if phase=='deviation':row({3:1},bound)
    for i,c in enumerate(problem['classes']):
        row(dict(enumerate(m[i])),problem['upper'][i]-fixed[i])
        row(dict(enumerate(-m[i])),fixed[i]-problem['lower'][i])
        if c=='stock':row(dict(enumerate(m[i])),problem['single_cap']-fixed[i])
    row(dict(enumerate(categories[0]@m)),problem['equity_cap']-categories[0]@fixed)
    if problem['budget'] is not None:
        for i,r in enumerate(problem['scenarios']):
            row({**dict(enumerate(-r@m)),4:-1,5+i:-1},float(r@fixed))
            row({5+i:-1},0)
        row({4:1,**{5+i:float(p/.05) for i,p in enumerate(problem['probabilities'])}},problem['budget'])
    return P,q,np.asarray(eq+inequalities),np.asarray(eb+bounds),len(eq),0. if phase=='min_cash' else float(offset@offset)


def reduction_rows(solve,attempt,ai,A,b,k):
    """Prove exact row implication on the validated original solver matrix.

    This checks all original coefficient classes and their tightest RHS, not
    a producer-provided reduced matrix. The full matrix must already have passed
    independent economic reconstruction. No approximate comparison may justify
    omitting a row. Legacy certificates have neither protocol nor row metadata.
    """
    if 'numerical_protocol' not in solve:
        require('row_reduction' not in solve and
                all(not any(key in a for key in ('equilibrate_enable','retry_mode','row_reduction'))
                    for a in solve['attempts']),
                'incomplete numerical protocol metadata')
        return None
    require(solve['numerical_protocol']=='exact-rows-verified-retry-v1' and
            'row_reduction' not in solve,'unknown numerical protocol')
    reduced=ai==0 or solve['attempts'][0]['status'] not in ('Solved','AlmostSolved')
    require(attempt['retry_mode']==('exact_rows' if reduced else 'original') and
            type(attempt['equilibrate_enable']) is bool and
            attempt['equilibrate_enable']==(ai==0 or not reduced),'fixed numerical retry policy')
    if not reduced:
        require('row_reduction' not in attempt,'original attempt must preserve all rows')
        return None
    reduction=attempt['row_reduction']
    require(set(reduction)=={'selected_rows','omitted_slack'} and
            reduction['omitted_slack']=='b_minus_Ax','row reduction format')
    selected=reduction['selected_rows']
    require(isinstance(selected,list) and all(type(i) is int for i in selected),
            'row selection integer indices')
    # Dense exact grouping is deliberately independent of production's sparse
    # hash map. Each group can contribute only its first minimum-bound row.
    coefficients,groups=np.unique(A[k:],axis=0,return_inverse=True)
    expected=list(range(k))
    for group,row in enumerate(coefficients):
        members=np.flatnonzero(groups==group)+k
        tight=int(members[np.argmin(b[members])])
        if not np.any(row) and b[tight]>=0:continue
        expected.append(tight)
    require(selected==sorted(expected),'row reduction must preserve exact tightest constraints')
    return np.asarray(selected,dtype=int)


def certificate(problem,record,target=None):
    solves=record['solves'];require(bool(solves),'missing solver attempts')
    require(solves[0]['phase']=='full','first phase must enforce full investment')
    preceding=None;last_x=None
    for number,solve in enumerate(solves):
        phase=solve['phase'];bound=solve['cash_bound']
        if number:
            require(solves[0]['status']=='PrimalInfeasible','cash phase without verified full infeasibility')
            require(phase==('min_cash' if number==1 else 'deviation') and number<=2,'phase sequence')
        if phase=='deviation':
            require(solves[1]['status']=='Solved','deviation without minimum cash')
            close(bound,float(solves[1]['x'][3])+1e-8,'lexicographic cash bound',atol=1e-14)
        else:require(bound is None,'unexpected cash bound')
        P,q,A,b,k,constant=matrix_model(problem,phase,bound)
        model=solve['model']
        for key,expected in [('P',P),('A',A)]:
            packed=model[key]
            require(packed['shape']==list(expected.shape),'QP sparse matrix shape')
            indices,ptr,values=packed['indices'],packed['indptr'],packed['data']
            require(isinstance(indices,list) and isinstance(ptr,list) and isinstance(values,list) and
                    len(indices)==len(values) and len(ptr)==expected.shape[1]+1 and
                    all(type(i) is int and 0<=i<expected.shape[0] for i in indices) and
                    all(type(i) is int and 0<=i<=len(values) for i in ptr) and
                    ptr[0]==0 and ptr[-1]==len(values) and
                    all(a<=b for a,b in zip(ptr,ptr[1:])),'QP sparse index/offset structure')
            require(all(all(a<b for a,b in zip(indices[ptr[j]:ptr[j+1]],indices[ptr[j]+1:ptr[j+1]]))
                        for j in range(len(ptr)-1)),'QP sparse canonical index order')
            mat=sparse.csc_matrix((packed['data'],packed['indices'],packed['indptr']),shape=packed['shape']).toarray()
            close(mat,expected,'independent economic QP '+key,atol=2e-12)
            if key=='A':original_A=mat
        close(model['q'],q,'QP objective q',atol=2e-12);close(model['b'],b,'QP constraints b',atol=2e-12)
        original_b=np.asarray(model['b'],float)
        require(model['equality_rows']==k,'QP cone partition');close(model['objective_constant'],constant,'objective constant')
        attempts=solve['attempts'];require(1<=len(attempts)<=2,'numeric retry count')
        verified_status='NUMERICAL_FAILURE'
        for ai,attempt in enumerate(attempts):
            require(attempt['max_iter']==(200 if ai==0 else 400) and
                    attempt['tolerance']==(1e-9 if ai==0 else 1e-10),'same-problem retry parameters')
            # Exact row identity uses the saved, independently checked original
            # numeric matrix. The dense A/b above remain the independent economic
            # coordinates for every KKT/Farkas acceptance calculation below.
            selected=reduction_rows(solve,attempt,ai,original_A,original_b,k)
            if attempt['status']=='EXCEPTION':continue
            x=np.asarray(attempt['x'],float);z=np.asarray(attempt['z'],float)
            if selected is not None:
                slack=np.asarray(attempt['s'],float)
                require(x.shape==q.shape and z.shape==b.shape and slack.shape==b.shape,
                        'original coordinate lifted vectors')
                omitted=np.ones(len(b),dtype=bool);omitted[selected]=False
                require(np.all(z[omitted]==0),'omitted row dual must be exactly zero')
                expected_slack=original_b-sparse.csc_matrix(original_A)@x
                expected_slack[~np.isfinite(expected_slack)]=np.nan
                require(np.array_equal(slack[omitted],expected_slack[omitted],equal_nan=True),
                        'omitted row affine slack reconstruction')
            if attempt['status']=='PrimalInfeasible':
                require(z.shape==b.shape and np.isfinite(z).all() and np.linalg.norm(z)>0,'Farkas vector')
                normal=z/np.linalg.norm(z);station=float(np.max(np.abs(A.T@normal)))
                cone=float(max(0,-np.min(normal[k:],initial=0)))
                separation=float(b@normal);ok=station<=2e-6 and cone<=2e-6 and separation<-2e-6
                cert=attempt['certificate']
                require(cert['verified']==ok,'infeasibility certificate classification')
                close([cert['stationarity'],cert['cone_violation'],cert['b_dot_z'],cert['normalization']],
                      [station,cone,separation,np.linalg.norm(z)],'Farkas independent residuals',atol=2e-12)
                close(cert['normalized_z'],normal,'Farkas normalized vector',atol=2e-12)
                if ok:verified_status='PrimalInfeasible'
            elif attempt['status'] in ('Solved','AlmostSolved'):
                require(x.shape==q.shape and z.shape==b.shape and np.isfinite(x).all() and np.isfinite(z).all(),'solution vector')
                residual=A@x-b
                feasibility=float(max(np.max(np.abs(residual[:k]),initial=0),np.max(residual[k:],initial=0)))
                cone=float(max(0,-np.min(z[k:],initial=0)));station=float(np.max(np.abs(P@x+q+A.T@z)))
                primal=float(.5*x@P@x+q@x);dual=float(-.5*x@P@x-b@z);gap=abs(primal-dual)
                close([attempt['primal_objective'],attempt['dual_objective']],[primal,dual],
                      'reported solver objectives',atol=2e-8)
                slack=np.asarray(attempt['s'],float)
                require(slack.shape==b.shape and np.isfinite(slack).all(),'solver slack vector')
                w=problem['mapping']@x[:3]+problem['fixed'];stocks=np.array(problem['classes'])=='stock'
                economic=float(max(abs(w.sum()+x[3]-1),np.max(problem['lower']-w,initial=0),
                    np.max(w-problem['upper'],initial=0),np.max(w[stocks]-problem['single_cap'],initial=0),
                    w[stocks].sum()-problem['equity_cap'],np.max(-x[:4],initial=0),
                    np.max(np.abs(x[:3][~np.array(problem['active_categories'])]),initial=0)))
                risk=independent_tail(-problem['scenarios']@w,problem['probabilities'])
                excess=0. if problem['budget'] is None else max(0.,risk-problem['budget'])
                cash_excess=max(0.,float(x[3]-bound)) if phase=='deviation' else 0.
                tol=1e-9 if phase=='min_cash' else 2e-6
                ok=max(feasibility,cone,station,gap)<=tol and max(economic,excess)<=2e-6 and cash_excess<=1e-10
                if ok:
                    close(A@x+slack,b,'solved slack equation',atol=2e-6)
                    require(np.min(slack[k:],initial=0)>=-2e-6 and
                            np.max(np.abs(slack[:k]),initial=0)<=2e-6,'solved slack cone')
                evidence=attempt['validation']
                require(evidence['verified']==ok,'solution verification classification')
                # Keep dense stationarity above for independent mathematical acceptance.
                # Compare recorded residuals with the same CSC arithmetic order, using
                # only independently reconstructed matrices (never producer matrices).
                station_evidence=float(np.max(np.abs(sparse.csc_matrix(P)@x+q+sparse.csc_matrix(A).T@z)))
                values=dict(feasibility=feasibility,dual_cone=cone,stationarity=station_evidence,primal_objective=primal,
                    dual_objective=dual,absolute_gap=gap,weighted_cvar=risk,risk_excess=excess,
                    cash_band_excess=cash_excess,economic_violation=economic,optimality_tolerance=tol)
                for key,value in values.items():close(evidence[key],value,'independent KKT '+key,atol=2e-11)
                if ok:verified_status='Solved'
            if verified_status!='NUMERICAL_FAILURE':
                require(ai==len(attempts)-1,'retry after already verified solve')
        require(solve['status']==verified_status,'solver status not independently justified')
        require(solve['x']==attempts[-1].get('x') and solve['z']==attempts[-1].get('z'),'top-level solver vectors')
        for key in ('primal_objective','dual_objective','primal_residual','dual_residual'):
            require(solve[key]==attempts[-1].get(key),'top-level solver diagnostics '+key)
        if verified_status=='Solved':last_x=np.asarray(solve['x'])
        preceding=verified_status
    if target is not None:
        require(preceding=='Solved','target from unverified solve')
        cash_branch=len(solves)>1
        require(record['status']==('FULL_INFEASIBLE' if cash_branch else 'SOLVED')
                and record['full_infeasible_verified']==cash_branch,'projection final status')
        if cash_branch:
            require(len(solves)==3,'cash allocation missing deviation phase')
            close(record['minimum_cash'],solves[1]['x'][3],'minimum cash evidence')
        w=problem['mapping']@last_x[:3]+problem['fixed']
        verify_dict(target['raw_asset_weights'],dict(zip(problem['codes'],w)),'target solved weights',atol=2e-12)
        c=np.array([[x==kind for x in problem['classes']] for kind in ('stock','treasury','gold')],float)
        close(target['category_weights'],c@w,'category weights')
        close(target['active_cash'],last_x[3] if cash_branch else 0.,'active cash')
        close(record['category_objective'],np.sum((c@w-problem['base'])**2),'category objective')
        close(record['cash_tolerance'],1e-8,'cash band protocol',atol=0)
    else:
        require(record['status'] in ('NUMERICAL_FAILURE','CASH_INFEASIBLE'),'failed projection status')
        require(record['full_infeasible_verified']==(solves[0]['status']=='PrimalInfeasible'),'failed full-infeasibility classification')
        require((record['status']=='NUMERICAL_FAILURE' and preceding=='NUMERICAL_FAILURE') or
                (record['status']=='CASH_INFEASIBLE' and len(solves)==2 and preceding=='PrimalInfeasible'),
                'failed projection evidence')


def audit_risk(account: Path, inputs: Path, cfg: dict) -> dict:
    def check():
        account_path=Path(account);root=Path(inputs).parent;manifest(root)
        require(read_json(root/'config.json')==cfg,'audit config differs')
        data,holdings,targets,status=reconstruct(account_path,inputs,cfg)
        scores=verify_scores(data,cfg);states=verify_states(data);budget=calibration(data,cfg)
        arm=status['arm'];active=ACTIVE[arm];treasury='CBA00621' if arm=='B0' else '511010.SH'
        needed=({treasury} if active[1] else set())|({'518880.SH'} if active[2] else set())
        from .audit_stream import JsonRecords, JsonByKey
        byday=JsonByKey(targets,'signal_date')
        monitor=pd.read_csv(account_path/'monitor.csv',float_precision='round_trip')
        events=pd.read_csv(account_path/'events.csv',float_precision='round_trip')
        require(not monitor.date.duplicated().any() and not events.date.duplicated().any(),'duplicate risk/event date')
        expected=list(holdings)
        require(monitor.date.tolist()==expected,'monitor calendar coverage')
        require(status['last_monitor_date']==expected[-1],'last monitor date must cover the last booked day')
        require(set(events.date)<=set(monitor.date),'orphan event row')
        solvers=JsonRecords(account_path/'solver.jsonl')
        solverby=JsonByKey(solvers,'date')
        certificate_reader=CertificateReader(account_path)
        q={};base=None;episode=None;refs=set();current_breaches=frozen_breaches=0;cap_breaches=0
        for row in monitor.itertuples(index=False):
            day=int(row.date);state=holdings[day];weights=state['weights']
            refresh=day in data['weekly'] or day==next(iter(holdings))
            nextq={c:float(w) for c,w in scores.loc[day].q5_weight.items() if w>0} if active[0] and refresh else q
            codes=sorted(set(weights)|set(q)|set(nextq)|needed)
            ref=f'monitor-risk/{day}.npz';require(row.current_risk_ref==ref,'current risk reference')
            snap=load_window(contained(account_path,ref),data,day,codes);refs.add(ref)
            require(str(snap['timing'])=='current_monitor','current timing')
            close(snap['budget'],budget,'monitor budget')
            close(snap['actual_weights'],[weights.get(c,0.) for c in codes],'current actual weights')
            current=independent_tail(-snap['returns']@snap['actual_weights'],snap['probabilities'])
            order=state['order'];order_risk=None
            if order is not None:
                post=f'posttrade-risk/{day}.npz';refs.add(post)
                require(row.order_risk_ref==post,'frozen posttrade reference')
                frozen=load_window(contained(account_path,post),data,order['signal_date'])
                require(str(frozen['timing'])=='posttrade_frozen' and str(frozen['order_risk_ref'])==order['risk_ref']
                        and str(frozen['order_id'])==fingerprint(order),'frozen decision identity')
                archived=data['_window_store_reader'].snapshot(contained(account_path,order['risk_ref']))
                for key in ('codes','start_dates','end_dates','returns','probabilities'):
                    require(np.array_equal(frozen[key],archived[key]),'frozen risk changed after decision')
                close(frozen['budget'],budget,'frozen budget')
                require(set(weights)<=set(map(str,frozen['codes'])),'frozen window omitted holdings')
                close(frozen['actual_weights'],[weights.get(str(c),0) for c in frozen['codes']],'post-fee actual weights')
                order_risk=independent_tail(-frozen['returns']@frozen['actual_weights'],frozen['probabilities'])
                close([row.order_cvar,row.order_excess],[order_risk,order_risk-budget],'frozen monitor risk')
            else:
                require(pd.isna(row.order_cvar) and pd.isna(row.order_excess) and pd.isna(row.order_risk_ref),'fake frozen observation')
            close([row.current_cvar,row.current_excess],[current,current-budget],'current CVaR monitor',atol=2e-13)
            equity,single=(1.,1.) if arm in ('T','G','S') else (float(states.loc[day].hybrid_stock),float(states.loc[day].single_cap))
            stockweights=[w for c,w in weights.items() if data['classes'][c]=='stock']
            close([row.single_cap_excess,row.equity_cap_excess],
                  [max(stockweights,default=0)-single,sum(stockweights)-equity],'actual cap diagnostics')
            current_breaches+=current-budget>cfg['risk_tolerance']
            frozen_breaches+=order_risk is not None and order_risk-budget>cfg['risk_tolerance']
            cap_breaches+=max(max(stockweights,default=0)-single,sum(stockweights)-equity)>cfg['risk_tolerance']
            breach=current-budget>cfg['risk_tolerance'] or (order_risk is not None and order_risk-budget>cfg['risk_tolerance'])
            continuing=episode is not None and episode['active']
            if not continuing:
                episode=dict(event_id=f'cvar-{day}' if breach else None,first_trigger_date=day if breach else None,
                    duration_days=0,maximum_excess=0.,corrective_order_ids=[],resolved_date=None)
            episode.update(schema_version=1,date=day,active=bool(breach),triggered_today=bool(breach and not continuing),
                           order_excess=None if order_risk is None else order_risk-budget,current_excess=current-budget)
            if breach:episode['duration_days']+=1
            elif continuing:episode['resolved_date']=day
            if episode['event_id']:
                episode['maximum_excess']=max(episode['maximum_excess'],current-budget,order_risk-budget if order_risk is not None else 0)
            risk_trigger=arm=='R2' and breach
            reason='weekly_and_risk' if refresh and risk_trigger else 'weekly' if refresh else 'risk' if risk_trigger else None
            require(scalar_text(row.decision_reason)==reason,'decision/event policy')
            require(scalar_text(row.event_id)==episode['event_id'] and row.active==episode['active'],'monitor event state')
            if refresh:
                q=nextq
                if sum(active)==1:base=np.asarray(active,float)
                else:
                    _,_,r,_=window(data,day,codes);columns=[]
                    if active[0]:columns.append(sum(r[-60:,codes.index(c)]*w for c,w in q.items()))
                    if active[1]:columns.append(r[-60:,codes.index(treasury)])
                    if active[2]:columns.append(r[-60:,codes.index('518880.SH')])
                    vol=np.std(np.column_stack(columns),axis=0,ddof=1);require((vol>1e-8).all(),'inverse-vol domain')
                    base=np.zeros(3);base[np.array(active)]=(1/vol)/sum(1/vol)
            target=byday.get(day)
            if reason:
                riskref=f'risk/{day}.npz';problemref=f'problems/{day}.json';certref=f'certificates/{day}.json'
                refs.add(riskref);rs=load_window(contained(account_path,riskref),data,day,codes)
                require(str(rs['timing'])=='order_decision','order risk timing')
                close(rs['budget'],budget,'decision archived budget')
                close(rs['actual_weights'],[weights.get(c,0) for c in codes],'decision actual weights')
                problem_record=data['_window_store_reader'].problem(read_json(contained(account_path,problemref)))
                snapshot=problem_record['snapshot']
                require(problem_record['date']==day and problem_record['arm']==arm and problem_record['risk_ref']==riskref,'problem provenance')
                require(snapshot['date']==day and snapshot['q']==q and snapshot['active_categories']==list(active),'snapshot deterministic q/categories')
                close(snapshot['base'],base,'snapshot inverse volatility base')
                expected_prices={c:float(data['prices'][np.searchsorted(data['dates'],day),data['codes'].index(c)]) for c in codes}
                verify_dict(snapshot['prices'],expected_prices,'snapshot current prices')
                for flag in ('can_buy','can_sell'):
                    require(snapshot[flag]=={c:bool(data['quotes'].loc[(day,c),flag]) for c in codes},'snapshot direction flags')
                close([snapshot['equity_cap'],snapshot['single_cap']],[equity,single],'snapshot current caps')
                require(snapshot['budget']==(budget if arm in ('R1','R2') else None),'snapshot budget')
                ps=problem_record['state'];require(ps['date']==day,'problem state date')
                verify_dict(ps['units'],state['units'],'problem actual quantities')
                close([ps['cash'],ps['previous_nav']],[state['cash'],state['nav']],'problem actual cash/NAV',atol=1e-6)
                require(day in solverby and solverby[day]['problem_ref']==problemref,
                        'solver journal problem binding')
                cert=certificate_reader.read(certref,solverby[day])
                if target is not None:
                    require(target['reason']==reason and target['q']==q and target['active_categories']==list(active),'target deterministic q/reason')
                    require(target['risk_ref']==riskref and target['problem_ref']==problemref and target['certificate_ref']==certref,'target refs')
                    close(target['base'],base,'target inverse vol base')
                    close([target['equity_cap'],target['single_cap']],[equity,single],'target limits')
                    require(target['budget']==snapshot['budget'],'target budget')
                    require(row.outcome==target['outcome'],'monitor target outcome')
                else:
                    require(status['status']=='failed' and status['failed_date']==day and row.outcome=='decision_failed','missing scheduled target')
                if arm in ('T','G','S'):
                    require(problem_record['problem'] is None and cert['status']=='PURE_REFERENCE' and not cert['solves'],'pure reference solver')
                    expected_w={c:q.get(c,0) if arm=='S' else float(c==(treasury if arm=='T' else '518880.SH')) for c in codes}
                    require(target is not None,'pure target absent')
                    verify_dict(target['raw_asset_weights'],expected_w,'pure target')
                    close(target['category_weights'],active,'pure category target')
                    close(target['active_cash'],0.,'pure cash target')
                else:
                    problem=economic_problem(data,day,state,q,base,active,arm,budget,codes)
                    persisted=problem_record['problem'];require(persisted is not None,'missing economic problem')
                    for key,value in problem.items():
                        if key in ('codes','classes','active_categories','budget'):
                            require(persisted[key]==value,'economic problem '+key)
                        else:close(persisted[key],value,'independent economic problem '+key,atol=2e-12)
                    for key in ('mapping','fixed','lower','upper','base','equity_cap','single_cap','active_categories'):
                        close(rs[key],problem[key],'risk snapshot economic '+key,atol=2e-12)
                    certificate(problem,cert,target)
                if arm=='R2' and breach and target is not None and target['frozen_order'] and target['frozen_order']['delta']:
                    episode['corrective_order_ids'].append(target['order_id'])
            else:
                require(target is None and row.outcome=='observe_only','unscheduled target')
            event_rows=events[events.date==day]
            if episode['event_id']:
                require(len(event_rows)==1,'missing event snapshot')
                er=event_rows.iloc[0]
                for key,value in episode.items():
                    got=scalar_text(er[key])
                    if key=='corrective_order_ids':
                        require(json.loads(got)==value,'corrective order chain')
                    elif value is None:require(got is None,'event null '+key)
                    elif isinstance(value,(float,np.floating)):close(got,value,'event '+key,atol=2e-13)
                    else:require(got==value,'event transition '+key)
            else:require(event_rows.empty,'invented event')
        require(set(solverby)=={int(r.date) for r in monitor.itertuples() if scalar_text(r.decision_reason) is not None},'solver decision coverage')
        actual={p.relative_to(account_path).as_posix() for folder in ('risk','monitor-risk','posttrade-risk')
                for p in (account_path/folder).glob('*.npz')}
        require(actual==refs,'orphan/missing risk snapshot')
        for folder in ('problems','certificates'):
            require({p.name for p in (account_path/folder).glob('*.json')}==
                    {str(day)+'.json' for day in solverby},'orphan/missing '+folder+' record')
        certificate_reader.verify_coverage()
        data['_window_store_reader'].verify_unchanged()
        return dict(execution_completed=status['status']=='completed',current_cvar_breaches=int(current_breaches),
            frozen_cvar_breaches=int(frozen_breaches),actual_cap_breaches=int(cap_breaches),
            risk_coverage_complete=True,
            financial_constraints_always_satisfied=not(current_breaches or frozen_breaches or cap_breaches))
    result=checked_call('risk',check,evidence_kind(inputs))
    if not result['passed']:
        result.update(risk_coverage_complete=False,financial_constraints_always_satisfied=None)
    return result
