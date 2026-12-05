"""Recalculate saved prediction metrics without importing fitting code."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root):
    receipt=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    for p,h in receipt['artifacts'].items():assert sha(root/p)==h,p
    stats=json.loads((root/'results.json').read_text(encoding='utf-8'))
    rows=list(csv.DictReader((root/'predictions.csv').open(encoding='utf-8-sig')))
    pooled={}
    for kind in ['linear','mlp','binary']:
        part=[r for r in rows if r['model']==kind]
        assert len(part)==138 and len({r['source_row_id'] for r in part})==138
        l=np.array([float(r['actual_loss']) for r in part]);p=np.array([float(r['score']) for r in part])
        pooled[kind]=dict(samples=len(l),positives=int((l>.03).sum()),
            auc=float(roc_auc_score(l>.03,p)),spearman=float(spearmanr(l,p).statistic))
        if kind!='binary':pooled[kind].update(mae_pp=float(abs(l-p).mean()*100),rmse_pp=float(np.sqrt(((l-p)**2).mean())*100))
        else:pooled[kind]['brier']=float(((p-(l>.03))**2).mean())
        for year in ['2024','2025','2026']:
            a=[r for r in part if r['year']==year];t=stats[year][kind]
            l=np.array([float(r['actual_loss']) for r in a]);p=np.array([float(r['score']) for r in a]);y=l>.03
            raw=np.array([float(r['raw_score']) for r in a]);np.testing.assert_array_equal(p,np.clip(raw,0,1))
            assert len(a)==t['samples'] and int(y.sum())==t['positives']
            check=dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
                spearman=spearmanr(l,p).statistic,mean_score=p.mean())
            alarm=p>=t['selection_frozen_threshold']
            check.update(alerts=alarm.sum(),recall=alarm[y].mean(),false_positive_rate=alarm[~y].mean())
            if kind=='binary':check['brier']=((p-y)**2).mean()
            else:check.update(mae_pp=abs(l-p).mean()*100,rmse_pp=np.sqrt(((l-p)**2).mean())*100,tail_mae_pp=abs(l[y]-p[y]).mean()*100)
            for k,v in check.items():np.testing.assert_allclose(v,t[k],rtol=0,atol=1e-12,err_msg=year+kind+k)
    prior=root.with_name('risk-predictor-three-models-v1')
    exact=(sha(root/'predictions.csv')==sha(prior/'predictions.csv') and sha(root/'results.json')==sha(prior/'results.json'))
    assert exact
    report=dict(status='passed',prediction_rows=len(rows),unique_evaluation_anchors=138,models=9,
        artifact_sha_verified=True,saved_metrics_recomputed=True,same_config_rerun_predictions_exact=exact,
        pooled_secondary_only=pooled,audit_code_sha256=sha(Path(__file__)))
    (root/'independent-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
