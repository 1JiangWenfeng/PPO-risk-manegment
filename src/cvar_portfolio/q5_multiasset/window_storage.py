"""Versioned lossless storage of repeated risk scenarios, never a risk calculation.

The producer hashes the actual scenarios passed to it. Readers must reconstruct
them independently and match that digest before exposing the logical old format.
"""
from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np

from cvar_portfolio.etf.artifacts import atomic_json


STORE = 'inputs/risk-window-store/metadata.json'
FORMAT = 'q5-price-window-v1'


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(values):
    array = np.asarray(values, dtype='<f8', order='C')
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('stored risk scenarios must be finite matrices')
    digest = hashlib.sha256()
    digest.update(json.dumps({'shape': list(array.shape), 'dtype': '<f8', 'order': 'C'},
                             sort_keys=True, separators=(',', ':')).encode('ascii'))
    digest.update(array.tobytes(order='C'))
    return digest.hexdigest()


def prepare_window_store(run_root, panel):
    """Freeze one numeric panel after inputs/prices.parquet and before sealing.

    Exclusive directory creation prevents overwriting an earlier prepared store.
    The complete price history and original axes are retained (including NaNs).
    """
    root = Path(run_root).resolve()
    source = root / 'inputs/prices.parquet'
    source_sha = _sha(source)
    folder = root / Path(STORE).parent
    folder.mkdir(exist_ok=False)
    matrix = np.lib.format.open_memmap(folder / 'prices.npy', mode='w+', dtype='<f8',
                                      shape=panel.prices.shape)
    for start in range(0, len(panel.dates), 32):
        matrix[start:start+32] = panel.prices[start:start+32]
    matrix.flush()
    del matrix
    np.save(folder / 'dates.npy', np.asarray(panel.dates, dtype='<i8'), allow_pickle=False)
    atomic_json(folder / 'codes.json', list(panel.codes))
    files = {name: _sha(folder / name) for name in ('prices.npy', 'dates.npy', 'codes.json')}
    atomic_json(folder / 'metadata.json', dict(format=FORMAT, shape=list(panel.prices.shape),
        dtype='<f8', order='C', source='inputs/prices.parquet', source_sha256=source_sha,
        files=files))


class WindowStoreWriter:
    """A per-account descriptor writer; no array reconstruction or correction."""
    def __init__(self, run_root):
        self.root = Path(run_root).resolve()
        path = self.root / STORE
        metadata = json.loads(path.read_text(encoding='utf-8'))
        if metadata.get('format') != FORMAT:
            raise ValueError('unknown risk window storage format')
        self.metadata_sha = _sha(path)
        if (metadata.get('source') != 'inputs/prices.parquet'
                or set(metadata.get('files', {})) != {'prices.npy', 'dates.npy', 'codes.json'}):
            raise ValueError('unexpected shared window source or files')
        expected = {self.root / metadata['source']: metadata['source_sha256'],
                    **{path.parent / name: digest for name, digest in metadata['files'].items()}}
        self.identities = {}
        for file, digest in expected.items():
            if not file.resolve().is_relative_to(self.root) or _sha(file) != digest:
                raise ValueError('shared window source/file identity mismatch')
            self.identities[file] = _identity(file)
        self.identities[path] = _identity(path)

    def verify_unchanged(self):
        for path, identity in self.identities.items():
            if _identity(path) != identity:
                raise ValueError('shared window store changed during account')

    @classmethod
    def for_account(cls, account):
        root = Path(account).resolve().parent.parent
        return cls(root) if (root / STORE).exists() else None

    def descriptor(self, window, values=None):
        actual = window.returns if values is None else values
        return dict(format=FORMAT, store=STORE, store_sha256=self.metadata_sha,
                    codes=list(window.codes), start_dates=window.start_dates.tolist(),
                    end_dates=window.end_dates.tolist(), shape=list(actual.shape),
                    dtype='<f8', order='C', producer_sha256=_digest(actual))


def problem_evidence(problem, window, writer=None):
    """Avoid dataclasses.asdict's full matrix copy and the repeated JSON matrix."""
    result = {}
    for field in fields(problem):
        value = getattr(problem, field.name)
        if field.name == 'scenarios' and writer is not None:
            result[field.name] = writer.descriptor(window, value)
        else:
            result[field.name] = value.tolist() if isinstance(value, np.ndarray) else value
    return result
