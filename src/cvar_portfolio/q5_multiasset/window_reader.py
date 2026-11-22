"""Independent read-only decoding of price-window-v1 (no producer imports).

One reader belongs to one audit, validating the immutable shared files once.
Each descriptor's axes, version and actual producer digest are always checked.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _contained(root, name):
    _require(isinstance(name, str) and name and not Path(name).is_absolute(),
             'window reference must be relative')
    target = (root / name).resolve()
    _require(target.is_relative_to(root), 'window reference escapes run')
    return target


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class WindowStoreReader:
    def __init__(self, run_root):
        self.root = Path(run_root).resolve()
        self.stores = {}
        self.identities = {}

    def verify_unchanged(self):
        for path, identity in self.identities.items():
            _require(_identity(path) == identity, 'shared window store changed during audit')

    def _store(self, descriptor):
        name = descriptor['store']
        path = _contained(self.root, name)
        _require(name == 'inputs/risk-window-store/metadata.json', 'unexpected window store')
        key = (name, descriptor['store_sha256'])
        if key in self.stores:
            return self.stores[key]
        _require(_hash_file(path) == descriptor['store_sha256'], 'window metadata SHA mismatch')
        meta = json.loads(path.read_text(encoding='utf-8'))
        _require(meta['format'] == 'q5-price-window-v1' and meta['dtype'] == '<f8'
                 and meta['order'] == 'C', 'window store version or numeric layout')
        source = _contained(self.root, meta['source'])
        _require(meta['source'] == 'inputs/prices.parquet', 'unexpected window source')
        _require(_hash_file(source) == meta['source_sha256'], 'window source SHA mismatch')
        self.identities[path] = _identity(path)
        self.identities[source] = _identity(source)
        _require(set(meta['files']) == {'prices.npy', 'dates.npy', 'codes.json'}, 'window files')
        for filename, expected in meta['files'].items():
            file = _contained(self.root, (path.parent / filename).relative_to(self.root).as_posix())
            _require(_hash_file(file) == expected, 'window cache SHA mismatch: ' + filename)
            self.identities[file] = _identity(file)
        dates = np.load(path.parent / 'dates.npy', mmap_mode='r', allow_pickle=False)
        prices = np.load(path.parent / 'prices.npy', mmap_mode='r', allow_pickle=False)
        codes = json.loads((path.parent / 'codes.json').read_text(encoding='utf-8'))
        _require(dates.ndim == 1 and dates.dtype == np.dtype('<i8')
                 and len(dates) > 252 and np.all(dates[1:] > dates[:-1]), 'window date axis')
        _require(isinstance(codes, list) and len(codes) == len(set(codes))
                 and all(isinstance(c, str) and c for c in codes), 'window code axis')
        _require(prices.dtype == np.dtype('<f8') and prices.flags.c_contiguous
                 and list(prices.shape) == meta['shape'] == [len(dates), len(codes)], 'window panel shape')
        value = dates, prices, {c: i for i, c in enumerate(codes)}
        self.stores[key] = value
        return value

    def decode(self, descriptor):
        _require(descriptor.get('format') == 'q5-price-window-v1'
                 and descriptor.get('dtype') == '<f8' and descriptor.get('order') == 'C',
                 'unknown window descriptor format')
        dates, prices, positions = self._store(descriptor)
        codes = descriptor['codes']
        _require(isinstance(codes, list) and len(codes) > 0 and len(codes) == len(set(codes)),
                 'window descriptor code axis')
        _require(set(codes) <= set(positions), 'window descriptor unknown code')
        starts, ends = np.asarray(descriptor['start_dates']), np.asarray(descriptor['end_dates'])
        _require(starts.shape == ends.shape == (252,), 'window descriptor interval count')
        first = int(np.searchsorted(dates, starts[0]))
        _require(np.array_equal(starts, dates[first:first+252])
                 and np.array_equal(ends, dates[first+1:first+253]), 'window descriptor dates')
        _require(descriptor['shape'] == [252, len(codes)], 'window descriptor matrix shape')
        block = prices[first:first+253, [positions[c] for c in codes]]
        _require(np.isfinite(block).all() and (block > 0).all(), 'window prices incomplete')
        values = np.asarray(block[1:] / block[:-1] - 1., dtype='<f8', order='C')
        _require(np.isfinite(values).all(), 'window return domain')
        header = json.dumps({'shape': list(values.shape), 'dtype': '<f8', 'order': 'C'},
                            sort_keys=True, separators=(',', ':')).encode('ascii')
        digest = hashlib.sha256(header + values.tobytes(order='C')).hexdigest()
        _require(digest == descriptor['producer_sha256'], 'window original producer digest mismatch')
        return values

    def snapshot(self, path):
        with np.load(path, allow_pickle=False) as archive:
            result = {k: archive[k] for k in archive.files}
        if 'returns_descriptor' in result:
            _require('returns' not in result, 'ambiguous window storage')
            descriptor = json.loads(str(result.pop('returns_descriptor')))
            for key in ('codes', 'start_dates', 'end_dates'):
                _require(np.array_equal(result[key], descriptor[key]), 'window snapshot axis mismatch: ' + key)
            result['returns'] = self.decode(descriptor)
        return result

    def problem(self, record):
        problem = record.get('problem')
        if problem is not None and isinstance(problem.get('scenarios'), dict):
            descriptor = problem['scenarios']
            _require(list(problem['codes']) == descriptor['codes'], 'problem window code axis')
            # Lists preserve the original logical serialization and fingerprints.
            problem['scenarios'] = self.decode(descriptor).tolist()
        return record
