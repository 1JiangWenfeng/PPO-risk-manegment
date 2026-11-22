"""Exact output roots, shared admission, and output-local storage only."""
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from cvar_portfolio.q5_multiasset import output_paths as paths
from cvar_portfolio.q5_multiasset import pipeline, sources, supervisor


@pytest.fixture
def roots(tmp_path_factory, monkeypatch):
    # Keep Windows filenames below MAX_PATH, including report UUID suffixes.
    tmp_path = tmp_path_factory.mktemp('p')
    repo = tmp_path/'repo'
    external = tmp_path/'external/q5-stock-bond-gold'
    monkeypatch.setattr(paths, 'EXTERNAL_OUTPUT_ROOT', external)
    monkeypatch.setattr(supervisor, 'REPO', repo)
    monkeypatch.setattr(pipeline, 'REPO', repo)
    monkeypatch.setattr(sources, '_REPO', repo)
    return repo, (repo/'artifacts/q5-stock-bond-gold', external)


@pytest.mark.parametrize('index', [0, 1])
def test_both_exact_roots_shared_and_exclusive(roots, index):
    repo, allowed = roots
    run = allowed[index]/'研究-v1'
    assert supervisor.run_path(run) == pipeline._run_path(run) == run
    assert sources.reserve_run(run.parent, run.name) == run
    # Stage admission permits an existing directory; reserving never reuses it.
    assert supervisor.run_path(run) == pipeline._run_path(run) == run
    with pytest.raises(sources.ResearchError) as raised:
        sources.reserve_run(run.parent, run.name)
    assert raised.value.code == 'OUTPUT_EXISTS'
    assert not (repo/'src').exists()  # No source/model copy to output storage.


@pytest.mark.parametrize('name', ['.hidden', '.locks', '.processes', 'CON', 'NUL.txt',
    'COM1', 'LPT9.log', 'bad:name', 'bad*name', 'bad?name', 'bad|name',
    'bad<name', 'bad>name', 'bad"name', 'trailing.', 'trailing ', 'control\x01'])
@pytest.mark.parametrize('index', [0, 1])
def test_invalid_names_rejected_identically(roots, name, index):
    _, allowed = roots
    run = allowed[index]/name
    for validate in (supervisor.run_path, pipeline._run_path):
        with pytest.raises(ValueError) as raised:
            validate(run)
        assert raised.value.code == 'OUTPUT_PATH'
    with pytest.raises(sources.ResearchError) as raised:
        sources.reserve_run(allowed[index], name)
    assert raised.value.code == 'OUTPUT_PATH'
    assert not allowed[index].exists()


@pytest.mark.parametrize('suffix', ['nested/run', '../outside/run', 'run/../escape'])
@pytest.mark.parametrize('index', [0, 1])
def test_nested_and_traversal_rejected(roots, suffix, index):
    _, allowed = roots
    run = allowed[index]/suffix
    for validate in (supervisor.run_path, pipeline._run_path):
        with pytest.raises(ValueError):
            validate(run)
    with pytest.raises(sources.ResearchError):
        sources.reserve_run(allowed[index], suffix)


def test_unapproved_external_root_and_root_itself_rejected(roots, tmp_path):
    _, allowed = roots
    for run in (tmp_path/'unauthorized/run', *allowed):
        for validate in (supervisor.run_path, pipeline._run_path):
            with pytest.raises(ValueError):
                validate(run)
        with pytest.raises(sources.ResearchError):
            sources.reserve_run(run.parent, run.name)


def directory_link(link, target):
    link.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        # Junctions need no symlink privilege on Windows; all targets are tmp.
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)],
                       capture_output=True, check=True)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize('location', ['root', 'ancestor', 'run', 'alias'])
def test_links_and_parent_drift_fail_before_reservation(roots, tmp_path, location):
    _, allowed = roots
    external = allowed[1]
    run = external/'run'
    target = tmp_path/'target'
    if location == 'root':
        directory_link(external, target)
    elif location == 'ancestor':
        directory_link(external.parent, target)
    elif location == 'run':
        directory_link(run, target)
    else:
        external.mkdir(parents=True)
        alias = tmp_path/'alias'
        directory_link(alias, external)
        run = alias/'run'
        target = external
    for validate in (supervisor.run_path, pipeline._run_path):
        with pytest.raises(ValueError) as raised:
            validate(run)
        assert raised.value.code == 'OUTPUT_PATH'
    with pytest.raises(sources.ResearchError) as raised:
        sources.reserve_run(run.parent, run.name)
    assert raised.value.code == 'OUTPUT_PATH'
    assert not list(target.iterdir())


def test_cache_report_staging_and_disk_check_follow_external_run(roots, monkeypatch):
    _, allowed = roots
    run = sources.reserve_run(allowed[1], 'storage-layout')
    checked = []
    monkeypatch.setattr(pipeline.shutil, 'disk_usage',
                        lambda path: checked.append(path) or SimpleNamespace(free=123456))
    assert pipeline._capacity(run)['disk_free_bytes'] == 123456
    assert checked == [run]

    def infer(reference, original, rows, stage):
        assert stage.parent == run and stage.name.startswith('alpha-stage-')
        path = stage/'frozen_alpha/raw_score.npy'
        path.parent.mkdir(parents=True)
        pipeline.np.save(path, pipeline.np.array([1.]))
        return pipeline.np.array([1.])
    monkeypatch.setattr(pipeline, 'infer_scores', infer)
    cached = pipeline._infer_atomic(None, None, None, run)
    assert cached.tolist() == [1.]
    cached._mmap.close()
    assert (run/'alpha/frozen_alpha/raw_score.npy').is_file()
    monkeypatch.setattr(pipeline, 'manifest', lambda path: {
        'scope':'audit_pending', 'pending_outputs':list(pipeline.REPORT_FILES)})
    def build(source, stage):
        assert source == run and stage.parent == run.parent/'.locks'
        for name in pipeline.REPORT_FILES:
            pipeline._atomic_bytes(stage/name, b'output-layout-only')
        return {'outputs':sorted(pipeline.REPORT_FILES)}
    monkeypatch.setattr(pipeline, 'build_report', build)
    pipeline._atomic_report(run, run)
    assert all((run/name).is_file() for name in pipeline.REPORT_FILES)


def test_path_policy_is_bound_by_automatic_code_inventory():
    repo = Path(__file__).resolve().parents[2]
    identity = sources._code_identity(repo)
    relative = 'src/cvar_portfolio/q5_multiasset/output_paths.py'
    assert identity['files'][relative] == sources.sha256(repo/relative)
