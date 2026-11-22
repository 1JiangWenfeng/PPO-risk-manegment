"""Owned NPY storage: bounded writes, immutable mappings, no source caches."""
from copy import deepcopy
from pathlib import Path

import numpy as np


def readonly_mapping(value):
    """Only an OS read-only mapping may bypass a defensive array copy."""
    current = value
    while isinstance(current, np.ndarray):
        if isinstance(current, np.memmap):
            return current.mode == 'r' and not current.flags.writeable
        current = current.base
    return False


def copy_metadata(value):
    if isinstance(value, np.ndarray) and readonly_mapping(value):
        return value
    if isinstance(value, dict):
        return {k: copy_metadata(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(copy_metadata(v) for v in value)
    if isinstance(value, list):
        return [copy_metadata(v) for v in value]
    return deepcopy(value)


def save_array(path, value, rows=32, *, fortran_order=None):
    """Never retain the complete written mapping in the working set."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = np.asarray(value)
    if fortran_order is None:
        fortran_order = value.flags.f_contiguous and not value.flags.c_contiguous
    mapped = np.lib.format.open_memmap(path, mode='w+', dtype=value.dtype,
        shape=value.shape, fortran_order=fortran_order)
    for start in range(0, len(value), rows):
        mapped[start:start+rows] = value[start:start+rows]
    mapped.flush()
    mapped._mmap.close()
    return np.load(path, mmap_mode='r', allow_pickle=False)


class FactorStore(dict):
    """Original Factor45 _prepare dictionary with values immediately spilled.

    Indexing loads a read-only mapping on demand. Cached scalar values are
    stored in row order, since .at only reads them; formula input/reduction
    layouts, rolling windows and full cross-sectional universe stay original.
    """
    def __init__(self, folder):
        super().__init__()
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.serial = 0

    def __setitem__(self, key, value):
        if value is None:
            return super().__setitem__(key, None)
        path = self.folder / f'{self.serial:03d}-{key}.npy'
        self.serial += 1
        mapped = save_array(path, value, fortran_order=False)
        mapped._mmap.close()
        super().__setitem__(key, path)

    def __getitem__(self, key):
        path = super().__getitem__(key)
        return None if path is None else np.load(path, mmap_mode='r', allow_pickle=False)
