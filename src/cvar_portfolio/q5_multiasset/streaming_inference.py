"""Frozen model inference with disk-backed factor retention.

All formulas are invoked from the verified original package. Full date history
and full stock cross sections are passed to each extra formula. Factor45 uses
the original 480-date engine resets with 280 overlap, and its original NumPy
array layouts. Model prediction keeps the original entire-day batch size.
"""
import gc
import json
from pathlib import Path
import time

import numpy as np

from .streaming_storage import FactorStore, save_array, readonly_mapping


def streaming_engine(reference, full, vwap, turn, benchmark, folder):
    base = reference.predict.f45.Factor45Engine

    class StoredEngine(base):
        @property
        def pre(self):
            return self._stored_pre

        @pre.setter
        def pre(self, value):
            if value:
                raise ValueError('original factor engine initialization changed')
            self._stored_pre = FactorStore(folder)

    return StoredEngine(full, np.arange(full['close'].shape[1]), vwap, turn, benchmark, prepared=True)


def _record(scratch, phase, **details):
    import psutil
    info = psutil.Process().memory_info()
    value = dict(phase=phase, wall_time=time.time(), rss_bytes=info.rss,
                 peak_rss_bytes=getattr(info, 'peak_wset', info.rss), **details)
    with (scratch/'streaming-resources.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False)+'\n')


def stream_model_scores(reference, root, selection, quote, eligible, benchmark, dates, rows, first, scratch):
    """Same float32 predictions and call order as original predict.model_scores."""
    import lightgbm as lgb
    import torch
    import xgboost as xgb

    predict = reference.predict
    scratch = Path(scratch)
    torch.set_num_threads(2)
    lgb_model = lgb.Booster(model_str=(root/'models/lightgbm.txt').read_text(encoding='utf-8'))
    xgb_model = xgb.Booster(params={'nthread': 2})
    xgb_model.load_model(bytearray((root/'models/xgboost.ubj').read_bytes()))
    mlp = predict.load_mlp(root/'models/mlp91_c.pt')
    columns = selection['lightgbm_columns']
    if lgb_model.num_feature() != len(columns) or xgb_model.num_features() != len(predict.IDS91):
        raise ValueError('frozen model input dimensions changed')
    n = eligible.shape[1]
    # Own independent file handles: evict resident pages between formulas,
    # without closing the caller's market evidence or changing its lifetime.
    quote = {k: np.load(v.filename, mmap_mode='r') if isinstance(v,np.memmap) and readonly_mapping(v) else v
             for k,v in quote.items()}
    def release_pages():
        for key,value in quote.items():
            if isinstance(value,np.memmap):
                path=value.filename
                value._mmap.close()
                quote[key]=np.load(path,mmap_mode='r')
    def fields():
        return {k:quote[k] for k in predict.f45.FULL_FIELDS}
    extra_folder = scratch/'extra'; extra_folder.mkdir(exist_ok=False)
    _record(scratch, 'models_loaded', days=len(dates), stocks=n,
            factor_history='full', model_batch='full eligible cross section', engine_chunk=480, engine_overlap=280)
    for i, name in enumerate(predict.EXTRA_IDS):
        extras = predict.Factor91Extra(fields(), quote['turn'])
        values = extras.factor(name)
        saved = save_array(extra_folder/(name+'.npy'), values[rows])
        saved._mmap.close()
        del values, saved, extras
        release_pages()
        gc.collect()
        _record(scratch, 'extra_factor', factor=name, number=i+1)
    # Wilder recurrence is elementwise in stocks; full historical recurrence
    # is retained, and only independent columns are batched.
    path = scratch/'wilder.npy'
    a = np.lib.format.open_memmap(path, mode='w+', dtype=float, shape=eligible.shape)
    for start in range(0, n, 64):
        a[:, start:start+64] = predict.wilder_factor({k: v[:,start:start+64] for k,v in quote.items()})
    a.flush(); a._mmap.close()
    release_pages()
    wilder = np.load(path, mmap_mode='r')
    predictions = {}
    for name in ('LightGBM', 'XGBoost', 'MLP'):
        a = np.lib.format.open_memmap(scratch/(name+'.npy'), mode='w+', dtype=np.float32, shape=(len(rows),n))
        a[:] = np.nan
        a.flush(); a._mmap.close()
        predictions[name] = np.load(scratch/(name+'.npy'), mmap_mode='r+')
    extra_rows = [predict.IDS91.index(k) for k in predict.EXTRA_IDS]
    shared_rows = [predict.IDS91.index(k) for k in predict.f45.FROZEN_IDS]
    raw = np.empty((len(predict.IDS91), n))
    for chunk in range(first, rows[-1]+1, 480):
        end = min(len(dates), chunk+480)
        positions = np.flatnonzero((rows>=chunk)&(rows<end))
        if not len(positions):
            continue
        history = max(0, chunk-280)
        window = slice(history,end)
        engine = streaming_engine(reference, {k:v[window] for k,v in fields().items()},
            quote['vwap'][window], quote['turn'][window], benchmark[window], scratch/f'core-{chunk}')
        engine.pre['CAL_C23-309'] = wilder[window]
        _record(scratch, 'core_prepared', chunk=chunk, history=history, end=end)
        for i in positions:
            t = rows[i]; ok = eligible[t]
            raw[shared_rows] = engine.at(t-history)
            for j,name in zip(extra_rows,predict.EXTRA_IDS):
                mapped = np.load(extra_folder/(name+'.npy'), mmap_mode='r')
                raw[j] = mapped[i]
                mapped._mmap.close()
            tree, linear, mask = predict.transform_day(raw,ok)
            x = np.ascontiguousarray(tree[:,ok].T)
            predictions['LightGBM'][i,ok] = lgb_model.predict(x[:,columns],num_threads=2)
            predictions['XGBoost'][i,ok] = xgb_model.inplace_predict(x)
            inputs = np.ascontiguousarray(np.concatenate((linear[:,ok].T,mask[:,ok].T.astype(np.float32)),axis=1))
            with torch.inference_mode():
                predictions['MLP'][i,ok] = mlp(torch.from_numpy(inputs)).squeeze(-1).numpy()
        del engine
        release_pages()
        gc.collect()
        _record(scratch, 'core_scored', chunk=chunk, last_date=int(dates[rows[positions[-1]]]))
    for name,a in predictions.items():
        a.flush(); a._mmap.close()
        predictions[name] = np.load(scratch/(name+'.npy'), mmap_mode='r')
    return predictions
