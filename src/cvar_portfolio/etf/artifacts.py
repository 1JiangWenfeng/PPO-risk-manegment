"""Content identities, guarded paths and atomic ETF stage/checkpoint documents."""
from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .contracts import InvalidData


def fingerprint(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def contained(root: Path, relative: str) -> Path:
    rel = PureWindowsPath(relative)
    if rel.is_absolute() or rel.drive or '..' in rel.parts:
        raise InvalidData('artifact path escapes root')
    path = Path(root).joinpath(*rel.parts).resolve()
    if not path.is_relative_to(Path(root).resolve()): raise InvalidData('artifact path escapes root')
    return path


def jsonable(value):
    """Plain JSON for reports; date/datetime/Decimal fields have explicit schemas."""
    if isinstance(value, (date, datetime, Decimal)): return str(value)
    if isinstance(value, dict): return {str(k): jsonable(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [jsonable(v) for v in value]
    return value


def atomic_json(path: Path, payload: dict) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(jsonable(payload), stream, ensure_ascii=False, sort_keys=True,
                  separators=(',', ':'), allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_manifest(root: Path, manifest: dict) -> None:
    """Validate all declared files and recursively bound completed dependencies.

    Dependency paths and all output paths are relative to the same run root.
    An active recursion stack rejects cycles; dependency SHA binds its full
    manifest, including the upstream input hashes and its own dependencies.
    """
    def check(current, stack):
        if current.get('status') != 'completed' or not current.get('outputs'):
            raise InvalidData('manifest is not a complete materialized stage')
        for name, expected in current['outputs'].items():
            file = contained(root, name)
            if not file.is_file() or sha256(file) != expected:
                raise InvalidData(f'artifact missing or changed: {name}')
        for name, expected in current.get('external_files', {}).items():
            file = Path(name)
            if not file.is_file() or sha256(file) != expected:
                raise InvalidData(f'external input missing or changed: {name}')
        for name, expected in current.get('dependencies', {}).items():
            if name in stack: raise InvalidData('cyclic stage dependency')
            file = contained(root, name)
            if not file.is_file() or sha256(file) != expected:
                raise InvalidData(f'dependency missing or changed: {name}')
            check(read_json(file), stack | {name})
    check(manifest, set())
