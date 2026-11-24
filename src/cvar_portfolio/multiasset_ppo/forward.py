"""Annual, strictly matured-label Q5 training; frozen weights are never loaded.

The original package supplies feature transforms and model hyperparameters.
MLP optimizer/batching were absent from its provenance: the explicit defaults
below are a retrospective research implementation, not original-run recovery.
Each CLI phase runs in its own process; all source caches stay read-only.
"""
from pathlib import Path
import json
import hashlib
import numpy as np

A500_COLUMNS = ("CAL_C26-185", "CAL_C26-216", "CAL_C23-030",
                "CAL_C26-273", "CAL_C26-135")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def annual_rows(dates, factor_rows, year):
    """2018 begins the maturity window, not necessarily the signal window."""
    dates, rows = np.asarray(dates), np.asarray(factor_rows)
    if not 2019 <= year <= 2026:
        raise ValueError('annual Q5 experiment supports prediction years 2019 through 2026')
    if np.any(np.diff(dates) <= 0) or np.any(np.diff(rows) <= 0):
        raise ValueError('date/session order')
    safe = rows[rows + 6 < len(dates)]
    train = safe[(dates[safe + 6] >= 20180101) & (dates[safe + 6] < year * 10000 + 101)]
    prediction = rows[(dates[rows] >= year * 10000 + 101) & (dates[rows] < (year + 1) * 10000 + 101)]
    if not len(train) or not len(prediction):
        raise ValueError('missing annual train/prediction coverage')
    return train, prediction


def labels_day(close, eligible, t):
    entry, exit_ = close[t + 1], close[t + 6]
    valid = eligible[t] & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_) & (exit_ > 0)
    return valid, (exit_[valid] / entry[valid] - 1).astype(np.float32)


class FactorCache:
    def __init__(self, source, bundle, *, excluded_features=()):
        from cvar_portfolio.q5_multiasset.sources import load_reference
        self.source, self.bundle = Path(source), Path(bundle)
        self.reference = load_reference(self.bundle)
        self.factor = self.source / 'alpha/frozen_alpha'
        self.dates = np.load(self.source / 'inputs/risk-window-store/dates.npy')
        self.codes = np.load(self.factor / 'codes.npy').astype(str)
        self.rows = np.load(self.factor / 'factor-session-rows.npy')
        self.eligible = np.load(self.source / 'market-cache/prepared/eligible.npy', mmap_mode='r')
        self.close = np.load(self.source / 'market-cache/prepared/close.npy', mmap_mode='r')
        self.predict = self.reference.predict
        self.excluded_ids = [self.predict.IDS91.index(k) for k in excluded_features]
        self.core_ids = [self.predict.IDS91.index(k) for k in self.predict.f45.FROZEN_IDS]
        self.extra_ids = [self.predict.IDS91.index(k) for k in self.predict.EXTRA_IDS]
        if self.close.shape != self.eligible.shape or self.close.shape != (len(self.dates), len(self.codes)):
            raise ValueError('cache market axes')
        core = np.load(self.factor / 'core-rows.npy', mmap_mode='r')
        if core.shape != (len(self.rows), 45, len(self.codes)):
            raise ValueError('cache factor axes')
        core._mmap.close()
        if not np.array_equal(np.load(self.factor/'dates.npy'), self.dates[self.rows]):
            raise ValueError('cache date binding')

    def day(self, t):
        i = int(np.searchsorted(self.rows, t))
        if i == len(self.rows) or self.rows[i] != t:
            raise ValueError('missing factor day')
        raw = np.empty((91, len(self.codes)))
        core = np.load(self.factor/'core-rows.npy', mmap_mode='r')
        raw[self.core_ids] = core[i]
        core._mmap.close()
        for j, name in zip(self.extra_ids, self.predict.EXTRA_IDS):
            if j in self.excluded_ids:
                raw[j] = np.nan
                continue
            a = np.load(self.factor/'extra'/(name+'.npy'), mmap_mode='r')
            if a.shape != (len(self.rows), len(self.codes)):
                raise ValueError('extra factor axes')
            raw[j] = a[i]
            a._mmap.close()
        raw[self.excluded_ids] = np.nan
        return self.predict.transform_day(raw, self.eligible[t])


def prepare(source, bundle, out, year, *, excluded_features=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cache = FactorCache(source, bundle, excluded_features=excluded_features)
    train, prediction = annual_rows(cache.dates, cache.rows, year)
    counts = [int(labels_day(cache.close, cache.eligible, t)[0].sum()) for t in train]
    total = sum(counts)
    if not total:
        raise ValueError('no matured eligible labels')
    shapes = {'tree': (total, 91), 'linear': (total, 182), 'labels': (total,)}
    for name, shape in shapes.items():
        a = np.lib.format.open_memmap(out/(name+'.npy'), mode='w+', dtype=np.float32, shape=shape)
        a.flush(); a._mmap.close()
    offset = 0
    for i, t in enumerate(train):
        tree, linear, mask = cache.day(t)
        valid, labels = labels_day(cache.close, cache.eligible, t)
        end = offset + len(labels)
        values = {'tree': tree[:,valid].T,
                  'linear': np.concatenate((linear[:,valid].T, mask[:,valid].T.astype(np.float32)), axis=1),
                  'labels': labels}
        for name, value in values.items():
            a = np.load(out/(name+'.npy'), mmap_mode='r+')
            a[offset:end] = value
            a.flush(); a._mmap.close()
        offset = end
        if i % 25 == 0:
            print(json.dumps({'phase':'prepare', 'date':int(cache.dates[t]), 'samples':offset}), flush=True)
    np.save(out/'train_rows.npy', train)
    np.save(out/'prediction_rows.npy', prediction)
    np.save(out/'dates.npy', cache.dates[prediction])
    write_json(out/'stock_codes.json', cache.codes.tolist())
    evidence = {'year':year, 'samples':total, 'stocks':len(cache.codes),
                'first_signal':int(cache.dates[train[0]]), 'last_signal':int(cache.dates[train[-1]]),
                'first_maturity':int(cache.dates[train[0]+6]), 'last_maturity':int(cache.dates[train[-1]+6]),
                'cutoff_exclusive':year*10000+101, 'label':'close[t+6]/close[t+1]-1',
                'source':str(Path(source).resolve()), 'bundle':str(Path(bundle).resolve()),
                'cache_policy':'read-only; same-day unsupervised full eligible cross-section',
                'training_provenance_sha256':digest(Path(bundle)/'configs/training_provenance.json'),
                'strategy_sha256':digest(Path(bundle)/'configs/strategy.json'),
                'implementation_sha256':digest(__file__),
                'source_manifest_sha256':digest(Path(source)/'manifest.json'),
                'factor_manifest_sha256':digest(cache.factor/'manifest.json'),
                'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}}
    if excluded_features:
        evidence['excluded_features'] = list(excluded_features)
        evidence['exclusion_policy'] = 'always missing in train and prediction'
    write_json(out/'prepared.json', evidence)
    print(json.dumps(evidence), flush=True)
    return evidence


def make_mlp():
    from torch import nn
    return nn.Sequential(nn.Linear(182,64),nn.GELU(),nn.Dropout(.1),
                         nn.Linear(64,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))


def audit_source(out):
    """Hash full source bytes (including unused suffixes), never fit on them."""
    out=Path(out)
    target=out/'source-audit.json'
    if target.exists(): raise FileExistsError(target)
    evidence=json.loads((out/'prepared.json').read_text(encoding='utf-8'))
    source=Path(evidence['source'])
    if (digest(source/'manifest.json')!=evidence['source_manifest_sha256']
            or digest(source/'alpha/frozen_alpha/manifest.json')!=evidence['factor_manifest_sha256']):
        raise ValueError('source manifests changed since preparation')
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))['files']
    factor_manifest=json.loads((source/'alpha/frozen_alpha/manifest.json').read_text(encoding='utf-8'))['files']
    factor_files=['core-rows.npy','factor-session-rows.npy','rows.npy','dates.npy','codes.npy']
    extras=sorted(k for k in factor_manifest if k.startswith('extra/'))
    if len(extras)!=46: raise ValueError('source manifest requires all 46 extra factors')
    factor_files += extras
    required=['inputs/risk-window-store/dates.npy','market-cache/prepared/eligible.npy',
              'market-cache/prepared/close.npy']
    expected={k:manifest[k] for k in required}
    for k in factor_files:
        key='alpha/frozen_alpha/'+k
        if key not in manifest or manifest[key]!=factor_manifest[k]:
            raise ValueError('source manifests disagree: '+key)
        expected[key]=manifest[key]
    verified={}
    for k,sha in expected.items():
        actual=digest(source/k)
        if actual!=sha: raise ValueError('source payload hash mismatch: '+k)
        verified[k]=actual
        print(json.dumps({'phase':'source_audit','file':k,'verified':True}),flush=True)
    write_json(target,{'prepared_sha256':digest(out/'prepared.json'),
        'implementation_sha256':digest(__file__),'source_manifest_sha256':digest(source/'manifest.json'),
        'factor_manifest_sha256':digest(source/'alpha/frozen_alpha/manifest.json'),
        'scope':'full byte hashes only; no suffix values used for fitting or model selection',
        'verified':verified})


def train_model(out, name):
    implementation_sha=digest(__file__)
    out = Path(out)
    evidence = json.loads((out/'prepared.json').read_text(encoding='utf-8'))
    audit=json.loads((out/'source-audit.json').read_text(encoding='utf-8'))
    if audit['prepared_sha256']!=digest(out/'prepared.json'):
        raise ValueError('source audit/data binding changed')
    for key in ('source_manifest_sha256','factor_manifest_sha256'):
        if audit[key]!=evidence[key]:
            raise ValueError('source audit differs from prepared manifest identity')
    bundle = Path(evidence['bundle'])
    for key,file in [('training_provenance_sha256','training_provenance.json'),
                     ('strategy_sha256','strategy.json')]:
        if key in evidence and digest(bundle/'configs'/file)!=evidence[key]:
            raise ValueError('frozen supervised configuration changed')
    provenance = json.loads((bundle/'configs/training_provenance.json').read_text(encoding='utf-8'))
    strategy = json.loads((bundle/'configs/strategy.json').read_text(encoding='utf-8'))
    folder = out/name
    folder.mkdir(exist_ok=False)
    y = np.load(out/'labels.npy', mmap_mode='r')
    settings = provenance[name]
    # Validate bytes before fitting, so checkpoints cannot silently bind other data.
    for file in ('tree.npy' if name != 'MLP' else 'linear.npy', 'labels.npy'):
        if digest(out/file) != evidence['files'][file]:
            raise ValueError('prepared training data changed')
    if name == 'LightGBM':
        import lightgbm as lgb
        x = np.load(out/'tree.npy', mmap_mode='r')
        selected = np.ascontiguousarray(x[:,strategy['lightgbm_columns']])
        x._mmap.close()
        data = lgb.Dataset(selected, label=y, params=settings['params'])
        model = lgb.train(settings['params'], data, num_boost_round=settings['rounds'])
        checkpoint = folder/'model.txt'
        checkpoint.write_text(model.model_to_string(),encoding='utf-8')
    elif name == 'XGBoost':
        import xgboost as xgb
        class Batches(xgb.DataIter):
            def __init__(self):
                self.i = 0
                super().__init__(release_data=True)
            def reset(self): self.i = 0
            def next(self, input_data):
                if self.i >= len(y): return False
                x = np.load(out/'tree.npy', mmap_mode='r')
                end = min(self.i+32768, len(y))
                batch = np.array(x[self.i:end], copy=True)
                x._mmap.close()
                input_data(data=batch, label=np.array(y[self.i:end]))
                self.i = end
                return True
        data = xgb.QuantileDMatrix(Batches(), max_bin=settings['params']['max_bin'], nthread=6)
        model = xgb.train(settings['params'], data, num_boost_round=settings['rounds'])
        checkpoint = folder/'model.ubj'
        model.save_model(checkpoint)
    elif name == 'MLP':
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = make_mlp()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        rng = np.random.default_rng(42)
        losses = []
        for epoch, lr in enumerate(settings['params']['learning_rate_by_epoch']):
            for group in optimizer.param_groups: group['lr'] = lr
            order = rng.permutation(len(y))
            loss_sum = 0.
            for start in range(0,len(y),4096):
                indices = order[start:start+4096]
                x = np.load(out/'linear.npy', mmap_mode='r')
                batch = np.array(x[indices], copy=True)
                x._mmap.close()
                optimizer.zero_grad()
                prediction = model(torch.from_numpy(batch)).squeeze(-1)
                loss = torch.mean((prediction-torch.from_numpy(np.array(y[indices])))**2)
                if not torch.isfinite(loss): raise ValueError('nonfinite supervised MLP loss')
                loss.backward(); optimizer.step()
                loss_sum += float(loss.detach())*len(indices)
            losses.append(loss_sum/len(y))
            print(json.dumps({'model':name,'epoch':epoch+1,'mse':losses[-1]}),flush=True)
        checkpoint = folder/'model.pt'
        torch.save({'state_dict':model.state_dict()}, checkpoint)
        write_json(folder/'training.json', {'mse':losses, 'optimizer':'Adam', 'batch_size':4096,
                   'shuffle':'numpy.default_rng(42) permutation each epoch',
                   'status':'explicit research defaults; absent from original provenance'})
    else:
        raise ValueError('unknown model')
    write_json(folder/'trained.json', {'year':evidence['year'],'name':name,
        'last_maturity':evidence['last_maturity'], 'cutoff_exclusive':evidence['cutoff_exclusive'],
        'prepared_sha256':digest(out/'prepared.json'), 'checkpoint':checkpoint.name,
        'checkpoint_sha256':digest(checkpoint), 'settings':settings,
        'implementation_sha256':implementation_sha,'source_audit_sha256':digest(out/'source-audit.json'),
        'runtime_parameters':({'optimizer':'Adam','batch_size':4096,'torch_threads':2,
            'shuffle':'numpy.default_rng(42) permutation each epoch'} if name=='MLP'
            else {'params':settings['params'],'num_boost_round':settings['rounds'],
                  'input_batch_rows':32768 if name=='XGBoost' else 'full 42 selected columns'})})


def predict_model(out, name):
    out = Path(out)
    evidence = json.loads((out/'prepared.json').read_text(encoding='utf-8'))
    trained = json.loads((out/name/'trained.json').read_text(encoding='utf-8'))
    audit=json.loads((out/'source-audit.json').read_text(encoding='utf-8'))
    source=Path(evidence['source'])
    if (trained['source_audit_sha256']!=digest(out/'source-audit.json')
            or audit['prepared_sha256']!=digest(out/'prepared.json')
            or audit['source_manifest_sha256']!=digest(source/'manifest.json')
            or audit['factor_manifest_sha256']!=digest(source/'alpha/frozen_alpha/manifest.json')):
        raise ValueError('source audit/manifest identity changed before prediction')
    for key,sha in audit['verified'].items():
        if digest(source/key)!=sha:
            raise ValueError('source payload changed before prediction: '+key)
    checkpoint = out/name/trained['checkpoint']
    if trained['prepared_sha256'] != digest(out/'prepared.json') or digest(checkpoint) != trained['checkpoint_sha256']:
        raise ValueError('checkpoint/data binding changed')
    if (trained['name'] != name or trained['year'] != evidence['year']
            or trained['last_maturity'] >= trained['cutoff_exclusive']):
        raise ValueError('annual checkpoint cutoff mismatch')
    cache = FactorCache(evidence['source'], evidence['bundle'],
                        excluded_features=evidence.get('excluded_features', ()))
    strategy = json.loads((Path(evidence['bundle'])/'configs/strategy.json').read_text(encoding='utf-8'))
    if name == 'LightGBM':
        import lightgbm as lgb
        model = lgb.Booster(model_str=checkpoint.read_text(encoding='utf-8'))
    elif name == 'XGBoost':
        import xgboost as xgb
        model = xgb.Booster(params={'nthread':2}); model.load_model(checkpoint)
    else:
        import torch
        torch.set_num_threads(2)
        model = cache.predict.load_mlp(checkpoint)
    rows = np.load(out/'prediction_rows.npy')
    if (digest(out/'prediction_rows.npy') != evidence['files']['prediction_rows.npy']
            or digest(out/'dates.npy') != evidence['files']['dates.npy']
            or not np.array_equal(cache.dates[rows],np.load(out/'dates.npy'))):
        raise ValueError('prediction date binding changed')
    target = out/name/'scores.npy'
    if target.exists(): raise FileExistsError(target)
    scores = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=(len(rows),len(cache.codes)))
    scores[:] = np.nan
    for i,t in enumerate(rows):
        tree,linear,mask = cache.day(t)
        ok = cache.eligible[t]
        if name == 'LightGBM': values = model.predict(np.ascontiguousarray(tree[:,ok].T[:,strategy['lightgbm_columns']]),num_threads=2)
        elif name == 'XGBoost': values = model.inplace_predict(np.ascontiguousarray(tree[:,ok].T))
        else:
            batch = np.concatenate((linear[:,ok].T,mask[:,ok].T.astype(np.float32)),axis=1)
            with torch.inference_mode(): values = model(torch.from_numpy(batch)).squeeze(-1).numpy()
        if not np.isfinite(values).all(): raise ValueError('nonfinite predictions')
        scores[i,ok] = values
    scores.flush(); scores._mmap.close()
    write_json(out/name/'predicted.json', {'trained_sha256':digest(out/name/'trained.json'),
                                         'scores_sha256':digest(target),'dates_sha256':digest(out/'dates.npy')})


def assemble(year_dirs, out):
    """EMA is continuous across annual model changes, without future labels."""
    from cvar_portfolio.q5_multiasset.signals import ema_panel
    from cvar_portfolio.q5_multiasset.sources import load_reference
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    year_dirs = [Path(p) for p in year_dirs]
    evidence = [json.loads((p/'prepared.json').read_text(encoding='utf-8')) for p in year_dirs]
    years = [e['year'] for e in evidence]
    if years != list(range(2019, max(years)+1)):
        raise ValueError('annual panels must be contiguous from 2019')
    if len({tuple(e.get('excluded_features', ())) for e in evidence}) != 1:
        raise ValueError('annual panels must share a single feature exclusion policy')
    codes = json.loads((year_dirs[0]/'stock_codes.json').read_text(encoding='utf-8'))
    scores, dates, rows = [],[],[]
    for p,e in zip(year_dirs,evidence):
        for name in ('prediction_rows.npy','dates.npy','stock_codes.json'):
            if digest(p/name)!=e['files'][name]:
                raise ValueError('annual prediction axis changed: '+name)
        if json.loads((p/'stock_codes.json').read_text(encoding='utf-8')) != codes:
            raise ValueError('stock identity changed')
        values = []
        for name,weight in [('LightGBM',.375),('XGBoost',.375),('MLP',.25)]:
            record=json.loads((p/name/'predicted.json').read_text(encoding='utf-8'))
            trained=json.loads((p/name/'trained.json').read_text(encoding='utf-8'))
            if (record['trained_sha256'] != digest(p/name/'trained.json')
                    or trained['prepared_sha256'] != digest(p/'prepared.json')
                    or trained['year'] != e['year']
                    or trained['last_maturity'] >= e['cutoff_exclusive']):
                raise ValueError('annual model checkpoint binding changed')
            if digest(p/name/'scores.npy') != record['scores_sha256'] or digest(p/'dates.npy') != record['dates_sha256']:
                raise ValueError('prediction binding changed')
            values.append(weight*np.load(p/name/'scores.npy').astype(float))
        scores.append(sum(values)); dates.append(np.load(p/'dates.npy')); rows.append(np.load(p/'prediction_rows.npy'))
    scores, dates, rows = np.concatenate(scores),np.concatenate(dates),np.concatenate(rows)
    if np.any(np.diff(rows)!=1): raise ValueError('missing forward score day')
    reference = load_reference(Path(evidence[0]['bundle']))
    ranks,q = reference.model.q5_panel(scores,rows,span=15,buffer=2.25)
    for name,value in {'scores':scores,'dates':dates,'rows':rows,'ranks':ranks,'q':q,'ema':ema_panel(scores,rows)}.items():
        np.save(out/(name+'.npy'),value)
    write_json(out/'stock_codes.json',codes)
    write_json(out/'complete.json', {'years':years,'annual_evidence':evidence,
        'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()}})
