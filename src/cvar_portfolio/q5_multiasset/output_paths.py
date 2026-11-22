"""Standard-library-only whitelist shared by the controller and workers.

The source repository stays fixed; only direct children of these two output
roots may be research runs. No environment variable or CLI option extends it.
"""
from pathlib import Path, PureWindowsPath


EXTERNAL_OUTPUT_ROOT = Path('D:/AI风险管理/q5-stock-bond-gold')


def _plain_path(path):
    supplied = Path(path).absolute()
    if '..' in supplied.parts or supplied.resolve() != supplied:
        raise ValueError('output path must not contain links or parent traversal')
    # resolve also detects ancestor links, while explicit checks reject links
    # (including Windows junctions) even when they point back to the same path.
    for entry in (supplied, *supplied.parents):
        if entry.is_symlink() or entry.is_junction():
            raise ValueError('output path must not contain links or junctions')
    return supplied


def output_root(root, repo):
    root = _plain_path(root)
    allowed = {(Path(repo)/'artifacts/q5-stock-bond-gold').absolute(),
               EXTERNAL_OUTPUT_ROOT.absolute()}
    if root not in allowed:
        raise ValueError('output root must be repository artifacts/q5-stock-bond-gold '
                         'or D:/AI风险管理/q5-stock-bond-gold')
    return root


def run_name(name):
    windows = PureWindowsPath(name) if isinstance(name, str) else None
    if (not name or windows is None or windows.name != name or windows.drive or
            name.startswith('.') or any(c in name for c in '<>:"/\\|?*') or
            name.endswith((' ', '.')) or any(ord(c) < 32 for c in name) or windows.is_reserved()):
        raise ValueError('output has invalid run_id')
    return name


def run_path(out, repo):
    """Validate an existing stage or a prospective run without creating it."""
    supplied = Path(out).absolute()
    run_name(supplied.name)
    output_root(supplied.parent, repo)
    return _plain_path(supplied)
