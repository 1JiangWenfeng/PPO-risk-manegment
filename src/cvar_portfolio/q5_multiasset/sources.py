"""Read-only source binding and exclusive research output reservations."""
from contextlib import contextmanager
from importlib import import_module, metadata
import json
from pathlib import Path, PureWindowsPath
import platform
import subprocess
import sys
from types import SimpleNamespace

from cvar_portfolio.etf.artifacts import contained, fingerprint, sha256
from .contracts import ResearchError, validate_config


_REPO = Path(__file__).resolve().parents[3]
_MANIFEST_SHA = '540b0732d3de9df58e75ca1bc8052633f009c167b101ae93c613d1eb7a45d66f'
_PACKAGES = ('numpy', 'scipy', 'clarabel', 'pandas', 'polars', 'pytest',
             'torch', 'lightgbm', 'xgboost', 'matplotlib', 'openpyxl', 'pyarrow', 'PyYAML')
RUNTIME_FILES = ('scripts/run_q5_multiasset.py', 'scripts/audit_q5_multiasset.py',
                 'scripts/report_q5_multiasset.py', 'src/cvar_portfolio/__init__.py',
                 'src/cvar_portfolio/config.py', 'src/cvar_portfolio/contracts.py', 'src/cvar_portfolio/paths.py',
                 'src/cvar_portfolio/etf/__init__.py', 'src/cvar_portfolio/etf/artifacts.py',
                 'src/cvar_portfolio/etf/contracts.py')


def _verify_file(path: Path, expected: str) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise ResearchError('SOURCE_MISSING', f'source missing: {path}')
    actual = sha256(path)  # Streaming, including the large original stock table.
    if actual != expected:
        raise ResearchError('SOURCE_HASH', f'source hash mismatch: {path}; expected={expected}; actual={actual}')
    return {'path': str(path), 'sha256': actual, 'expected_sha256': expected,
            'matches_prior_registration': True, 'size_bytes': path.stat().st_size}


def _verify_bundle(bundle: Path, expected: str) -> dict:
    bundle = Path(bundle).resolve()
    manifest = bundle / 'configs/files.sha256.json'
    _verify_file(manifest, expected)
    entries = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(entries, dict) or not entries:
        raise ResearchError('REFERENCE_MANIFEST', 'empty or invalid original bundle manifest')
    verified = {}
    for relative, digest in entries.items():
        try:
            path = contained(bundle, relative)
        except ValueError as error:
            raise ResearchError('SOURCE_PATH', f'original manifest path escape: {relative}') from error
        if not isinstance(digest, str) or len(digest) != 64:
            raise ResearchError('REFERENCE_MANIFEST', f'invalid source digest: {relative}')
        verified[relative] = _verify_file(path, digest)['sha256']
    # Hash every original source and model before allowing any import. A new
    # unlisted Python file could otherwise be imported by a verified module.
    for directory, suffixes in (('q5risk', {'.py', '.pyd', '.so'}),
                                ('models', {'.txt', '.pt', '.ubj'})):
        for path in (bundle / directory).rglob('*'):
            if path.is_file() and path.suffix.lower() in suffixes:
                relative = path.relative_to(bundle).as_posix()
                if relative not in verified:
                    raise ResearchError('REFERENCE_MANIFEST', f'unlisted original source/model: {relative}')
    return verified


def _assert_strategy(bundle, cfg):
    strategy = json.loads((bundle / 'configs/strategy.json').read_text(encoding='utf-8'))
    checks = {
        'weights': {'LightGBM': .375, 'XGBoost': .375, 'MLP': .25},
        'ema': cfg['ema_span'], 'membership_buffer': cfg['membership_buffer'],
        'red_confirm': 3, 'red_equity_cap': .75,
        'cv': {'alpha': cfg['alpha'], 'lookback': cfg['risk_window'],
               'uniform_fraction': cfg['uniform_fraction'],
               'max_weight_multiple': cfg['max_weight_multiple']},
    }
    for key, expected in checks.items():
        if strategy.get(key) != expected:
            raise ResearchError('REFERENCE_PROTOCOL', f'original strategy {key} differs from approved design')
    # Exact source/strategy SHA also binds input columns and preprocessing.
    if len(strategy.get('lightgbm_columns', [])) != 42:
        raise ResearchError('REFERENCE_PROTOCOL', 'original input column selection changed')
    return strategy


def _check_loaded_reference(bundle):
    package_root = (bundle / 'q5risk').resolve()
    for name, module in tuple(sys.modules.items()):
        if name != 'q5risk' and not name.startswith('q5risk.'):
            continue
        file = getattr(module, '__file__', None)
        if file is None or not Path(file).resolve().is_relative_to(package_root):
            raise ResearchError('REFERENCE_CONFLICT', f'loaded {name} conflicts with verified q5risk package')
        for entry in getattr(module, '__path__', ()):
            if not Path(entry).resolve().is_relative_to(package_root):
                raise ResearchError('REFERENCE_CONFLICT', f'loaded {name} package path conflicts with q5risk')


@contextmanager
def _temporary_import_path(bundle):
    before, bytecode = sys.path.copy(), sys.dont_write_bytecode
    sys.path.insert(0, str(bundle))
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.path[:] = before
        sys.dont_write_bytecode = bytecode


def load_reference(bundle: Path, *, regime_only=False):
    """Return four original modules after complete bundle integrity checks.

    Imports perform no training or inference; no external bytecode is written.
    Existing conflicting q5risk imports fail instead of silently being reused.
    """
    bundle = Path(bundle).resolve()
    _check_loaded_reference(bundle)
    _verify_bundle(bundle, _MANIFEST_SHA)
    cfg = json.loads((_REPO / 'configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    _assert_strategy(bundle, validate_config(cfg))
    with _temporary_import_path(bundle):
        modules = {name: import_module(f'q5risk.{name}')
                   for name in (('regime',) if regime_only else ('predict', 'model', 'regime', 'allocator'))}
    _check_loaded_reference(bundle)
    regime = modules['regime']
    if (regime.MIN_TRAIN, regime.MAX_TRAIN) != (504, 756):
        raise ResearchError('REFERENCE_PROTOCOL', 'original HMM training window changed')
    return SimpleNamespace(**modules)


def load_regime_reference(bundle: Path):
    """Same complete bundle validation, without loading unused model DLLs."""
    return load_reference(bundle, regime_only=True)


def _code_identity(repo):
    def git(*args):
        result = subprocess.run(['git', '-C', str(repo), *args], capture_output=True,
                                text=True, encoding='utf-8', errors='replace', check=False)
        if result.returncode:
            raise ResearchError('CODE_VERSION', f'cannot bind Git code version: {result.stderr.strip()}')
        return result.stdout.strip()

    package = repo / 'src/cvar_portfolio/q5_multiasset'
    return {'git_head': git('rev-parse', 'HEAD'),
            'git_status': git('status', '--porcelain'),
            'files': {p.relative_to(repo).as_posix(): sha256(p)
                      for p in sorted(set(package.rglob('*.py')) | {repo/name for name in RUNTIME_FILES})}}


def bind_derived_dependencies(registered: dict) -> dict:
    """Bind the one implementation-required ETF child to its verified parent.

    The top-level nine-source protocol is unchanged. Neither the output filename
    nor the required inventory is supplied by the child's self-description.
    """
    try:
        entry = registered['etf_manifest']
        parent = Path(_verify_file(Path(entry['path']), entry['sha256'])['path'])
        digest = json.loads(parent.read_text(encoding='utf-8'))['outputs']['unified_panel.parquet']
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError('invalid child digest')
        child = contained(parent.parent, 'unified_panel.parquet')
    except (KeyError, TypeError, ValueError) as error:
        raise ResearchError('SOURCE_BINDING', 'invalid ETF dependency unified_panel.parquet') from error
    return {'etf_manifest/unified_panel.parquet':
            {**_verify_file(child, digest), 'parent_source': 'etf_manifest',
             'parent_sha256': entry['sha256'], 'relative_path': 'unified_panel.parquet'}}


def bind_sources(cfg: dict, repo: Path) -> dict:
    """Bind exact approved identities without changing any expected digest."""
    cfg, repo = validate_config(cfg), Path(repo).resolve()
    if repo != _REPO.resolve():
        raise ResearchError('SOURCE_PATH', 'repository root differs from fixed project root')
    verified = {}
    for name, entry in cfg['sources'].items():
        raw = entry['path']
        if PureWindowsPath(raw).is_absolute():
            path = Path(raw).resolve()  # Only the two exact approved raw sources.
        else:
            try:
                path = contained(repo, raw)
            except ValueError as error:
                raise ResearchError('SOURCE_PATH', f'source path escape: {name}') from error
        verified[name] = _verify_file(path, entry['sha256'])
    bundle = Path(verified['q5_manifest']['path']).parents[1]
    bundle_files = _verify_bundle(bundle, cfg['sources']['q5_manifest']['sha256'])
    strategy = _assert_strategy(bundle, cfg)
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {'schema_version': '1.0', 'mode': cfg['mode'], 'data_certified': False,
            'promotion_allowed': False, 'live_execution': False,
            'config_sha256': fingerprint(cfg), 'sources': verified,
            'derived_dependencies': bind_derived_dependencies(verified),
            'bundle': {'path': str(bundle), 'files': bundle_files,
                       'strategy_weights': strategy['weights'],
                       'lightgbm_columns': strategy['lightgbm_columns']},
            'environment': {'python': platform.python_version(),
                            'executable': sys.executable, 'platform': platform.platform(),
                            'packages': versions},
            'code': _code_identity(repo)}


def reserve_run(root: Path, run_id: str) -> Path:
    """Create one exclusive run under the only approved output root."""
    root = Path(root).resolve()
    if (root != (_REPO / 'artifacts/q5-stock-bond-gold').resolve() or
            not root.is_relative_to(_REPO.resolve())):
        raise ResearchError('OUTPUT_PATH', 'output root must be repository artifacts/q5-stock-bond-gold')
    name = PureWindowsPath(run_id) if isinstance(run_id, str) else None
    if (not run_id or name is None or name.name != run_id or name.drive or
            run_id in ('.', '..') or any(c in run_id for c in '<>:"/\\|?*') or
            run_id.endswith((' ', '.')) or any(ord(c) < 32 for c in run_id) or name.is_reserved()):
        raise ResearchError('OUTPUT_PATH', 'invalid run_id')
    target = (root / run_id).resolve()
    if target == root or not target.is_relative_to(root):
        raise ResearchError('OUTPUT_PATH', 'output escapes root')
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ResearchError('OUTPUT_EXISTS', f'run directory already exists: {target}') from error
    return target
