import pytest
from cvar_portfolio.etf.artifacts import fingerprint, sha256, validate_manifest
from cvar_portfolio.etf.contracts import InvalidData


def test_fingerprint_canonical_and_nonfinite():
    assert fingerprint({'b': 2, 'a': 1}) == fingerprint({'a': 1, 'b': 2})
    with pytest.raises(ValueError): fingerprint({'x': float('nan')})


def test_manifest_validates_files_and_refuses_escape(tmp_path):
    file = tmp_path/'result.json'; file.write_text('{}')
    manifest = {'status':'completed', 'outputs':{'result.json':sha256(file)}, 'dependencies':{}}
    validate_manifest(tmp_path, manifest)
    file.write_text('changed')
    with pytest.raises(InvalidData): validate_manifest(tmp_path, manifest)
    manifest['outputs'] = {'../outside': '0'*64}
    with pytest.raises(InvalidData): validate_manifest(tmp_path, manifest)
