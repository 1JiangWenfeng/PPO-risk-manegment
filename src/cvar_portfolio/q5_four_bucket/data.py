"""Selected immutable D1 inputs, mmap windows and explicit provenance."""
import importlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

from cvar_portfolio.etf.artifacts import sha256
from cvar_portfolio.q5_multiasset.regime import conditional_probabilities

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'configs/q5-four-bucket.json'
NEEDED = ('inputs/schema.json', 'inputs/states.parquet', 'market-cache/prices.npy',
          'market-cache/can_buy.npy', 'market-cache/can_sell.npy', 'signals-cache/q5.npy',
          'alpha/frozen_alpha/dates.npy', 'alpha/frozen_alpha/rows.npy',
          'calibration/budget.json', 'audits/inputs.json', 'config.json', 'source_manifest.json')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_child(root, relative):
    path = root / relative
    require(not Path(relative).is_absolute() and '..' not in Path(relative).parts, 'relative source path')
    require(path.resolve().is_relative_to(root.resolve()), 'source path escape')
    for part in (path, *path.parents):
        require(not part.is_symlink() and not (hasattr(part, 'is_junction') and part.is_junction()), 'linked path')
    return path


def identity(cfg):
    files = list((REPO/'src/cvar_portfolio/q5_four_bucket').glob('*.py'))
    files += [CONFIG, REPO/'scripts/run_q5_four_bucket.py']
    files += [REPO/f'src/cvar_portfolio/q5_multiasset/{n}.py' for n in
              ('contracts', 'execution', 'risk', 'regime', 'evaluation', 'streaming_storage')]
    files += [REPO/f'src/cvar_portfolio/{p}' for p in
              ('__init__.py','etf/__init__.py','etf/artifacts.py','etf/contracts.py','q5_multiasset/__init__.py')]
    return {'files': {p.relative_to(REPO).as_posix(): sha256(p) for p in files},
            'config': cfg, 'python': platform.python_version(), 'executable': sys.executable,
            'packages': {p: metadata.version(p) for p in ('numpy','pandas','pyarrow','matplotlib','psutil')}}


def bind(root, expected):
    root = Path(root)
    manifest = safe_child(root, 'manifest.json')
    require(sha256(manifest) == expected, 'old manifest SHA mismatch')
    entries = read(manifest)['files']
    verified = {}
    for name in NEEDED:
        path = safe_child(root, name)
        require(name in entries and sha256(path) == entries[name], 'input SHA mismatch: '+name)
        verified[name] = {'sha256': entries[name], 'bytes': path.stat().st_size}
    source = read(root/'source_manifest.json')
    bundle = Path(source['bundle']['path'])
    external = {}
    for name in ('q5risk/__init__.py', 'q5risk/regime.py'):
        path = safe_child(bundle, name)
        expected_file = source['bundle']['files'][name]
        require(sha256(path) == expected_file, 'regime code SHA mismatch')
        external[name] = expected_file
    # Only these two external modules are loaded, without model or fitting calls.
    for name, module in list(sys.modules.items()):
        if name == 'q5risk' or name.startswith('q5risk.'):
            require(Path(module.__file__).resolve().is_relative_to(bundle.resolve()), 'conflicting q5risk import')
    sys.path.insert(0, str(bundle))
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        regime = importlib.import_module('q5risk.regime')
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous
    require(Path(regime.__file__).resolve() == (bundle/'q5risk/regime.py').resolve(), 'wrong regime module')
    from types import SimpleNamespace
    return {'root': str(root), 'manifest_sha256': expected, 'files': verified,
            'external_regime': external, 'import_boundary': 'derived inputs only; no old accounts/runtime'}, SimpleNamespace(regime=regime)


class Inputs:
    def __init__(self, root, cfg, reference):
        root = Path(root)
        schema = read(root/'inputs/schema.json')
        self.cfg, self.reference = cfg, reference
        self.dates = np.asarray(schema['dates'], dtype=np.int64)
        self.codes, self.stocks = list(schema['codes']), list(schema['stock_codes'])
        self.positions = {c:i for i,c in enumerate(self.codes)}
        self.prices, self.buy, self.sell = [np.load(root/f'market-cache/{n}.npy', mmap_mode='r', allow_pickle=False)
                                             for n in ('prices','can_buy','can_sell')]
        self.q = np.load(root/'signals-cache/q5.npy', mmap_mode='r', allow_pickle=False)
        rows = np.load(root/'alpha/frozen_alpha/rows.npy', mmap_mode='r', allow_pickle=False)
        qdates = np.load(root/'alpha/frozen_alpha/dates.npy', mmap_mode='r', allow_pickle=False)
        require(np.array_equal(self.dates[rows], qdates), 'signal axis mismatch')
        require(self.q.shape == (len(rows), len(self.stocks)), 'q shape')
        require(len(set(self.codes)) == len(self.codes) and len(set(self.stocks)) == len(self.stocks), 'duplicate codes')
        require(set(self.stocks) <= set(self.codes), 'stock axis')
        require(np.all(np.diff(self.dates)>0), 'date axis')
        require(self.prices.shape == self.buy.shape == self.sell.shape == (len(self.dates),len(self.codes)), 'market shape')
        require(self.buy.dtype == self.sell.dtype == np.dtype(bool), 'flag type')
        self.qrows = {int(day):i for i,day in enumerate(qdates)}
        self.states = pd.read_parquet(root/'inputs/states.parquet')
        require(not self.states.date.duplicated().any(), 'duplicate state dates')
        self.state_index = self.states.set_index('date')
        require(read(root/'audits/inputs.json')['passed'] is True, 'old independent inputs audit not passed')
        require(read(root/'calibration/budget.json')['budget'] == cfg['budget'], 'budget mismatch')
        old_cfg = read(root/'config.json')
        for key in ('initial_cash','cost_per_side','unit_step','risk_window','vol_window','alpha','risk_tolerance'):
            require(old_cfg[key] == cfg[key], 'source protocol mismatch: '+key)
        self.days = np.flatnonzero((self.dates>=cfg['start']) & (self.dates<=cfg['end']))
        require(len(self.days)==cfg['days'] and self.dates[self.days[0]]==cfg['start'] and
                self.dates[self.days[-1]]==cfg['end'] and self.days[0]>=252, 'evaluation axis mismatch')

    def basket(self, day):
        values = np.asarray(self.q[self.qrows[int(self.dates[day])]], float)
        require(np.isfinite(values).all() and (values>=0).all() and abs(values.sum()-1)<1e-10, 'invalid frozen q')
        return {c:float(w) for c,w in zip(self.stocks, values) if w>0}

    def returns(self, day, codes):
        require(day>=252, '252 endpoint history required')
        p = self.prices[day-252:day+1, [self.positions[c] for c in codes]]
        require(np.isfinite(p).all() and (p>0).all(), 'incomplete risk prices')
        return p[1:]/p[:-1]-1

    def probabilities(self, day):
        return conditional_probabilities(self.reference, self.states, self.dates, int(day))

    def snapshot(self, day):
        q = self.basket(day)
        codes = [*q, '511010.SH','518880.SH']
        r = self.returns(day,codes)
        categories = np.column_stack((r[:,:len(q)] @ np.asarray(list(q.values())),r[:,-2:]))
        state = self.state_index.loc[int(self.dates[day])]
        return dict(date=int(self.dates[day]), q=q, returns=categories.tolist(),
                    probabilities=self.probabilities(day).tolist(), cap=float(state.hybrid_stock),
                    single_cap=float(state.single_cap))

    def quotes(self, day, codes):
        values = {c:float(self.prices[day,self.positions[c]]) for c in codes}
        require(all(np.isfinite(v) and v>0 for v in values.values()), 'invalid execution valuation')
        return values

    def flags(self, day, codes):
        return ({c:bool(self.buy[day,self.positions[c]]) for c in codes},
                {c:bool(self.sell[day,self.positions[c]]) for c in codes})

    def scheduled(self, day):
        if day == self.days[-1]:
            return False
        def week(d):
            stamp = pd.Timestamp(str(int(d)))
            return stamp.isocalendar()[:2]
        return day == self.days[0] or week(self.dates[day]) != week(self.dates[day+1])
