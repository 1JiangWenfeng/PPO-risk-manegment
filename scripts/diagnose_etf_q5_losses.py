"""Post-hoc diagnosis only: frozen predictions, zero-cost counterfactuals, no fitting."""
from pathlib import Path
from datetime import date,datetime
from decimal import Decimal as D
import sys,json,math
import numpy as np
import polars as pl
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.etf.artifacts import sha256,atomic_json
from cvar_portfolio.etf.data import read_quotes
from cvar_portfolio.etf.metrics import summarize_returns
from cvar_portfolio.research_etf_backtest import simulate,_frame
from cvar_portfolio.etf_q5_supervised import mlp_model
RUN=ROOT/'artifacts/etf-ranking/q5-supervised-20261118-v2'
BASE=ROOT/'artifacts/etf-ranking/research-backtest-skip-missing-20261118-v2'
TRAIN=ROOT/'artifacts/etf-ranking/local-research-20261118-v1'
OUT=ROOT/'artifacts/etf-ranking/q5-loss-diagnosis-20261118-v1'


def read_verified(root,name,receipt):
    p=root/name;assert sha256(p)==receipt['files'][name],name
    return p


def metric(r):return summarize_returns(np.asarray(r),1000000.)


def quality(frame,pred):
    y=frame['return_5d'].to_numpy();p=np.asarray(pred,dtype=float);m=np.isfinite(y)&np.isfinite(p);y=y[m];p=p[m]
    g=frame.filter(pl.Series(m)).select('signal_date').with_columns(pl.Series('y',y),pl.Series('p',p))
    groups=g.partition_by('signal_date');cor=[];within_loss=within_var=0.;between_var=0.;overall_mean=float(y.mean())
    for d in groups:
        yy=d['y'].to_numpy();pp=d['p'].to_numpy();yc=yy-yy.mean();pc=pp-pp.mean();within_loss+=float(((yc-pc)**2).sum());within_var+=float((yc**2).sum());between_var+=len(yy)*(yy.mean()-overall_mean)**2
        if len(yy)>=10 and np.ptp(yy)>0 and np.ptp(pp)>0:cor.append(float(spearmanr(yy,pp).statistic))
    return dict(rows=len(y),target_mean=float(y.mean()),prediction_mean=float(p.mean()),prediction_std=float(p.std()),mse=float(((p-y)**2).mean()),mse_zero=float((y*y).mean()),rank_ic=float(np.mean(cor)) if cor else None,within_day_r2=1-within_loss/within_var,between_date_target_variance_share=between_var/(between_var+within_var))


def main():
    OUT.mkdir(exist_ok=False)
    assert sha256(RUN/'delivery-manifest.json')=='c919a663f4abc439a0562b87e208f01b4a92fe2defdc671df636078d3438867e'
    assert sha256(BASE/'delivery-manifest.json')=='7ef6f1321e6d68b7173b638fae6cce6aeb5e97badbfb34919917c30bec7315b9'
    receipts={p:json.loads((p/'delivery-manifest.json').read_text(encoding='utf-8')) for p in (RUN,BASE,TRAIN)}
    for p,receipt in receipts.items():
        for name,h in receipt['files'].items():assert sha256(p/name)==h,(p,name)
    spec=json.loads((RUN/'run.json').read_text())['spec']
    atomic_json(OUT/'protocol.json',dict(purpose='posthoc diagnosis, no training or promotion',evaluation='2021-2023 already viewed',zero_cost_accounts=['ensemble_raw','ensemble_buffered','all_pool'],frozen_scores=True,inputs={str(p.relative_to(ROOT)):sha256(p/'delivery-manifest.json') for p in receipts},implementation=sha256(Path(__file__)),data_certified=False))
    scores=pl.read_parquet(RUN/'forward-scores.parquet');keys=pl.read_parquet(RUN/'sample-keys.parquet');labels=keys.filter(pl.col('label_valid')==True).select('signal_date','ts_code','return_5d','entry_date','exit_date')
    joined=scores.join(labels,on=['signal_date','ts_code'],how='inner');qrows=[];quintiles=[];ties=[];mix=[]
    for model in ('lgb','xgb','mlp','ensemble'):
        f=joined.filter(pl.col('model_id')==model)
        for year in (2021,2022,2023):
            g=f.filter(pl.col('signal_date').dt.year()==year);qrows.append(dict(model=model,year=year,**quality(g,g['raw_score'])))
        for k,g in f.partition_by('signal_date',as_dict=True).items():
            g=g.sort(['raw_score','ts_code'],descending=[False,False]);y=g['return_5d'].to_numpy();n=len(y)
            if n<10:continue
            # Diagnostic equal-count bins, deterministic code tie-break. Not a portfolio.
            bins=np.array_split(np.arange(n),5)
            quintiles.extend(dict(date=k[0],year=k[0].year,model=model,quintile=j+1,mean_label=float(y[ix].mean()),pool_label=float(y.mean()),n=len(ix)) for j,ix in enumerate(bins))
            x=g['raw_score'].to_numpy();take=math.ceil(.2*n);threshold=np.sort(x)[-take];count=int((x==threshold).sum());above=int((x>threshold).sum())
            ties.append(dict(date=k[0],model=model,n=n,unique_scores=int(g['raw_score'].n_unique()),boundary_tie_count=count,selected_from_boundary=take-above,ambiguous_boundary=count>take-above))
    pl.DataFrame(qrows).write_csv(OUT/'forward-quality.csv');pl.DataFrame(quintiles).write_csv(OUT/'label-quintiles.csv');pl.DataFrame(ties).write_csv(OUT/'score-ties.csv')
    pivot=scores.pivot(on='model_id',index=['signal_date','ts_code'],values='raw_score')
    for k,g in pivot.partition_by('signal_date',as_dict=True).items():
        e=g['ensemble'].to_numpy();var=e.var()
        for m,w in spec['ensemble_weights'].items():
            x=g[m].to_numpy();weighted=w*x;mix.append(dict(date=k[0],year=k[0].year,model=m,score_correlation=float(spearmanr(x,e).statistic),weighted_std=float(weighted.std()),ensemble_std=float(e.std()),covariance_share=float(np.mean((weighted-weighted.mean())*(e-e.mean()))/var)))
    pl.DataFrame(mix).write_csv(OUT/'ensemble-influence.csv')
    print('Frozen-score and quintile diagnosis complete',flush=True)
    # Explain costs on the exact recorded path, separate from a re-simulated account.
    costs=[]
    for root,names in ((RUN,[p.name for p in (RUN/'backtest').iterdir()]),(BASE,['all_pool_5bp','lambdarank_buffered_5bp','huber_buffered_5bp'])):
        for name in names:
            p=root/('backtest' if root==RUN else '')/name;ledger=pl.read_parquet(p/'ledger.parquet');nav=ledger['nav'].to_numpy();prev=np.r_[1e6,nav[:-1]];r=nav/prev-1;fees=ledger['fees'].to_numpy();gross=r+fees/prev
            for period in ('all',2021,2022,2023):
                mask=np.array([period=='all' or d.year==period for d in ledger['date']]);netm=metric(r[mask]);grossm=metric(gross[mask]);costs.append(dict(account=name,period=str(period),net_annualized=netm['annualized_return'],net_total_return=float(np.prod(1+r[mask])-1),same_path_before_fee_annualized=grossm['annualized_return'],annualized_fee_rate=float((fees[mask]/prev[mask]).sum()*252/mask.sum()),mean_exposure=float(ledger['exposure'].to_numpy()[mask].mean()),fees_cny=float(fees[mask].sum()),rejects=int(ledger['rejects'].to_numpy()[mask].sum())))
    pl.DataFrame(costs).write_csv(OUT/'cost-and-market.csv')
    print('Loading frozen models for fit/validation diagnostics (no fitting)',flush=True)
    import lightgbm as lgb,xgboost as xgb,torch
    torch.set_num_threads(2);tree=np.load(RUN/'tree.npy',mmap_mode='r');deep=np.load(RUN/'mlp.npy',mmap_mode='r');inp=json.loads((RUN/'model-inputs.json').read_text());ids=inp['xgb_factor_ids'];columns=[ids.index(x) for x in inp['lgb_factor_ids']];trainrows=[];structure=[]
    for year in (2020,2021,2022,2023):
        folder=RUN/f'version-{year}';lm=lgb.Booster(model_str=(folder/'lgb.txt').read_text());xm=xgb.Booster();xm.load_model(bytearray((folder/'xgb.ubj').read_bytes()));xm.set_param({'nthread':2});net=mlp_model(178);net.load_state_dict(torch.load(folder/'mlp.pt',weights_only=True));net.eval();info=json.loads((folder/'summary.json').read_text());xb=next(r['best_round'] for r in info if r['model']=='xgb')
        leaf=[x['num_leaves'] for x in lm.dump_model()['tree_info']];structure.append(dict(year=year,lgb_trees=len(leaf),lgb_min_leaves=min(leaf),lgb_max_leaves=max(leaf),lgb_used_features=int((lm.feature_importance()>0).sum()),xgb_best_round=xb,xgb_saved_trees=len(xm.get_dump())))
        fit_mean=None
        for part in ('fit','earlystop'):
            old=pl.read_ipc(TRAIN/f'version-{year}/{part}.ipc').select('signal_date','ts_code','return_5d');f=old.join(keys.select('signal_date','ts_code','row_id'),on=['signal_date','ts_code'],validate='1:1');ix=f['row_id'].to_numpy();y=f['return_5d'].to_numpy()
            if part=='fit':fit_mean=float(y.mean())
            pred={'lgb':lm.predict(tree[ix][:,columns],num_threads=2),'xgb':xm.predict(xgb.DMatrix(tree[ix]),iteration_range=(0,xb))}
            with torch.no_grad():pred['mlp']=net(torch.from_numpy(deep[ix])).squeeze(-1).numpy()
            for model,p in pred.items():
                result=quality(f,p);constant=float(np.mean((y-fit_mean)**2));trainrows.append(dict(year=year,part=part,model=model,fit_target_mean=fit_mean,mse_fit_mean=constant,mse_skill_vs_fit_mean=1-result['mse']/constant,**result))
    pl.DataFrame(trainrows).write_csv(OUT/'fit-validation-quality.csv');pl.DataFrame(structure).write_csv(OUT/'tree-capacity.csv')
    print('Reading bounded development quotes for independent label and 0bp checks',flush=True)
    source=ROOT/spec['source_manifest'];assert sha256(source)==spec['source_manifest_sha256']
    calendar=sorted({datetime.strptime(Path(s.replace('\\','/')).name[:8],'%Y%m%d').date() for s in pl.read_csv(source)['path']});next_day=dict(zip(calendar[:-1],calendar[1:]));days=[d for d in calendar if date(2021,1,1)<=d<=date(2023,12,31)]
    quote=read_quotes(Path(spec['source_root']),source,days[0],days[-1]);universe=pl.read_parquet(TRAIN/'universe-proxy.parquet');quote=quote.join(universe.select('trade_date','ts_code','event_isolated'),on=['trade_date','ts_code'],how='left',validate='1:1');lookup={};market={}
    for k,g in quote.partition_by('trade_date',as_dict=True).items():
        market[k[0]]={}
        for r in g.iter_rows(named=True):
            p=D(str(r['close']))*D(str(r['adj_factor']));valid=not r['event_isolated'];market[k[0]][r['ts_code']]=dict(price=p,valid=valid,tradable=bool(valid and r['volume_lots']>0 and r['amount_cny']>0));lookup[k[0],r['ts_code']]=float(p)
    observed=labels.filter(pl.col('signal_date')>=days[0]);dayindex={d:i for i,d in enumerate(calendar)};error=0.
    for r in observed.iter_rows(named=True):
        t=dayindex[r['signal_date']];assert r['entry_date']==calendar[t+1] and r['exit_date']==calendar[t+6]
        value=lookup[r['exit_date'],r['ts_code']]/lookup[r['entry_date'],r['ts_code']]-1;error=max(error,abs(value-r['return_5d']))
    assert error<1e-12;atomic_json(OUT/'label-check.json',dict(rows=observed.height,max_error=error,entry_offset=1,exit_offset=6))
    fresh=pl.read_parquet(RUN/'candidates.parquet');old=pl.read_parquet(BASE/'candidates.parquet');replays=[]
    for strategy in ('ensemble_raw','ensemble_buffered','all_pool'):
        c=(old if strategy=='all_pool' else fresh).filter(pl.col('strategy')==strategy);candidates={r['date']:r['selected'] for r in c.iter_rows(named=True)}
        result=simulate(days,next_day,market,candidates,D(0),D(1000000),D('0.00000001'),5,'carry_last_observed_no_trading');assert result['failure'] is None,result['failure'];folder=OUT/('zero-cost-'+strategy);folder.mkdir()
        for k in ('ledger','positions','fills','orders','stale_valuations'):_frame(result[k]).write_parquet(folder/(k+'.parquet'))
        ledger=pl.DataFrame(result['ledger']);nav=ledger['nav'].to_numpy();r=nav/np.r_[1e6,nav[:-1]]-1
        for period in ('all',2021,2022,2023):
            mask=np.array([period=='all' or d.year==period for d in days]);replays.append(dict(account=strategy,period=str(period),**metric(r[mask]),total_return=float(np.prod(1+r[mask])-1)))
        print('Completed no-fee diagnostic '+strategy,flush=True)
    pl.DataFrame(replays).write_csv(OUT/'zero-cost-summary.csv')
    # Freeze diagnostic outputs; all original artifacts are verified unchanged.
    for p,receipt in receipts.items():
        for name,h in receipt['files'].items():assert sha256(p/name)==h,(p,name)
    atomic_json(OUT/'status.json',dict(completed=True,trained_models=0,zero_cost_accounts=3,original_artifacts_unchanged=True,data_certified=False))
    atomic_json(OUT/'manifest.json',dict(files={p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file()}));print(str(OUT))

if __name__=='__main__':main()
