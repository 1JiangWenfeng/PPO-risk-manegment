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
                 peak_rss_bytes=getattr(info, 'peak_wset', info.rss),
                 private_bytes=getattr(info, 'private', info.vms),
                 peak_private_bytes=getattr(info, 'peak_pagefile', info.vms), **details)
    with (scratch/'streaming-resources.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False)+'\n')


def prepare_factor_rows(reference, quote, eligible, benchmark, dates, rows, first, scratch):
    """Finish original full-universe factors before importing model runtimes."""
    predict = reference.predict
    scratch = Path(scratch)
    n = eligible.shape[1]
    saved=save_array(scratch/'factor-session-rows.npy',np.asarray(rows,dtype=np.int64))
    saved._mmap.close()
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
    _record(scratch, 'factors_started', days=len(dates), stocks=n,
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
    row_path = scratch/'core-rows.npy'
    a = np.lib.format.open_memmap(row_path, mode='w+', dtype=float,
        shape=(len(rows), len(predict.f45.FROZEN_IDS), n))
    a.flush(); a._mmap.close()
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
        for start in range(0,len(positions),16):
            subset=positions[start:start+16]
            values=np.stack([engine.at(rows[i]-history) for i in subset])
            mapped=np.load(row_path,mmap_mode='r+')
            mapped[subset]=values
            mapped.flush()
            np.testing.assert_array_equal(mapped[subset],values)
            mapped._mmap.close()
            del values,mapped
        folder=engine.pre.folder
        del engine
        release_pages()
        gc.collect()
        # Only this call's exclusively-created, completed intermediate cache.
        # Row values have been read back exactly before removing its pre arrays.
        if folder.resolve().parent != scratch.resolve() or folder.name != f'core-{chunk}':
            raise ValueError('temporary core cache escaped scratch')
        files=list(folder.iterdir())
        if any(not p.is_file() or p.is_symlink() or p.suffix!='.npy' for p in files):
            raise ValueError('unexpected temporary core cache entry')
        removed_bytes=sum(p.stat().st_size for p in files)
        for p in files: p.unlink()
        folder.rmdir()
        _record(scratch, 'core_rows_saved', chunk=chunk, rows=len(positions),
            last_date=int(dates[rows[positions[-1]]]), removed_cache_bytes=removed_bytes,
            removed_cache_files=[str(p.relative_to(scratch)) for p in files])
    wilder._mmap.close()
    for value in quote.values():
        if isinstance(value,np.memmap): value._mmap.close()
    gc.collect()
    _record(scratch, 'factors_completed', rows=len(rows))


def predict_factor_rows(reference, root, selection, eligible, rows, positions, scratch):
    """Predict cached original rows, retaining the entire eligible-day batch.

    Production uses all rows and identity positions. Technical probes may select
    rows after complete factor preparation without changing any factor inputs.
    """
    import lightgbm as lgb
    import torch
    import xgboost as xgb

    predict=reference.predict
    scratch=Path(scratch)
    factor_rows=np.load(scratch/'factor-session-rows.npy',allow_pickle=False)
    positions=np.asarray(positions,dtype=np.int64)
    if (positions.shape!=np.shape(rows) or np.any(positions<0)
            or np.any(positions>=len(factor_rows)) or not np.array_equal(factor_rows[positions],rows)):
        raise ValueError('factor row identity mismatch')
    torch.set_num_threads(2)
    lgb_model=lgb.Booster(model_str=(root/'models/lightgbm.txt').read_text(encoding='utf-8'))
    xgb_model=xgb.Booster(params={'nthread':2})
    xgb_model.load_model(bytearray((root/'models/xgboost.ubj').read_bytes()))
    mlp=predict.load_mlp(root/'models/mlp91_c.pt')
    columns=selection['lightgbm_columns']
    if lgb_model.num_feature()!=len(columns) or xgb_model.num_features()!=len(predict.IDS91):
        raise ValueError('frozen model input dimensions changed')
    n=eligible.shape[1]
    predictions={}
    for name in ('LightGBM','XGBoost','MLP'):
        path=scratch/(name+'.npy')
        if path.exists(): raise FileExistsError(path)
        a=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(rows),n))
        for start in range(0,len(rows),32): a[start:start+32]=np.nan
        a.flush();a._mmap.close()
    extra_rows=[predict.IDS91.index(k) for k in predict.EXTRA_IDS]
    shared_rows=[predict.IDS91.index(k) for k in predict.f45.FROZEN_IDS]
    raw=np.empty((len(predict.IDS91),n))
    _record(scratch,'models_loaded',rows=len(rows),stocks=n,model_batch='full eligible cross section')
    for start in range(0,len(rows),32):
        core=np.load(scratch/'core-rows.npy',mmap_mode='r')
        predictions={name:np.load(scratch/(name+'.npy'),mmap_mode='r+') for name in ('LightGBM','XGBoost','MLP')}
        for i in range(start,min(start+32,len(rows))):
            t=rows[i];ok=eligible[t];position=positions[i]
            raw[shared_rows]=core[position]
            for j,name in zip(extra_rows,predict.EXTRA_IDS):
                mapped = np.load(scratch/'extra'/(name+'.npy'), mmap_mode='r')
                raw[j] = mapped[position]
                mapped._mmap.close()
            tree, linear, mask = predict.transform_day(raw,ok)
            x = np.ascontiguousarray(tree[:,ok].T)
            predictions['LightGBM'][i,ok] = lgb_model.predict(x[:,columns],num_threads=2)
            predictions['XGBoost'][i,ok] = xgb_model.inplace_predict(x)
            inputs = np.ascontiguousarray(np.concatenate((linear[:,ok].T,mask[:,ok].T.astype(np.float32)),axis=1))
            with torch.inference_mode():
                predictions['MLP'][i,ok] = mlp(torch.from_numpy(inputs)).squeeze(-1).numpy()
        core._mmap.close()
        for a in predictions.values(): a.flush();a._mmap.close()
    _record(scratch,'models_completed',rows=len(rows))
    return {name:np.load(scratch/(name+'.npy'),mmap_mode='r') for name in predictions}


def stream_model_scores(reference, root, selection, quote, eligible, benchmark, dates, rows, first, scratch):
    """Same float32 predictions as original predict.model_scores."""
    prepare_factor_rows(reference,quote,eligible,benchmark,dates,rows,first,scratch)
    return predict_factor_rows(reference,root,selection,eligible,rows,np.arange(len(rows)),scratch)
