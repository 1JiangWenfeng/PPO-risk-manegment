"""Pipeline orchestration: resume, manifests, locking and adapter wiring.

The resume tests inject fake runners (deterministic text artifacts) so stage
statuses and call counts are the only thing under test. The adapter tests at
the bottom call the production adapters: the ``data``/``features``/``regime``/
``alpha`` adapters at call-sequence level (their real inputs need the full
history of Stage 1-3 and the locked final-test window), and the ``backtest`` /
``evaluate`` adapters end to end on the synthetic frames of
``tests/integration/backtest_fixtures.py``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

import cvar_portfolio.pipeline.stages as stages_module
from cvar_portfolio.alpha.factors import FACTOR_MODEL_ID
from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import sha256_file
from cvar_portfolio.paths import REPO_ROOT
from cvar_portfolio.pipeline import run as pipeline_run
from cvar_portfolio.pipeline.run import (
    PipelineLockError,
    RunSpec,
    build_experiment_matrix,
    freeze_lock,
    run_pipeline,
    verify_lock,
    verify_manifest,
)
from cvar_portfolio.pipeline.stages import (
    STAGES,
    STAGE_NAMES,
    PipelineError,
    StageContext,
    StageRunner,
    stage_definition,
)

MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

#: Bytes a fake ``data`` runner records as the source-parquet hash.
SOURCE_HASH = "5c" * 32


# --------------------------------------------------------------------------- #
# Fake runners
# --------------------------------------------------------------------------- #
class FakeRunner:
    """Write deterministic text files for a stage and record its call."""

    def __init__(
        self, stage: str, calls: list[str], source_hash: str = SOURCE_HASH
    ) -> None:
        self.stage = stage
        self.calls = calls
        self.source_hash = source_hash

    def __call__(self, context: StageContext) -> dict[str, Path]:
        self.calls.append(self.stage)
        outputs: dict[str, Path] = {}
        for index, name in enumerate(stage_definition(self.stage).outputs):
            path = context.directory / name
            path.write_text(
                f"{context.run_id}:{self.stage}:{name}:{index}\n",
                encoding="utf-8",
            )
            outputs[name] = path
        if self.stage == "data":
            sidecar = context.directory / "panel.parquet.manifest.json"
            sidecar.write_text(
                json.dumps({"source_hash": self.source_hash}), encoding="utf-8"
            )
        return outputs


def fake_registry(calls: list[str]) -> dict[str, StageRunner]:
    return {stage.name: FakeRunner(stage.name, calls) for stage in STAGES}


def _respec(spec: RunSpec, config: ExperimentConfig) -> RunSpec:
    """Rebuild ``spec`` around ``config`` through the orchestrator's factory.

    Going through :func:`pipeline.run._make_spec` keeps ``config_hash``,
    ``strategy_hash`` and ``run_id`` consistent with the new configuration, so
    the only thing that moves is what the test changes.
    """
    return pipeline_run._make_spec(
        label=spec.label,
        kind=spec.kind,
        dimension=spec.dimension,
        config=config,
        template=spec.template,
        overlay=spec.overlay,
        changed_paths=spec.changed_paths,
    )


def _change(config: ExperimentConfig, section: str, **updates: Any) -> ExperimentConfig:
    return replace(config, **{section: replace(getattr(config, section), **updates)})


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN_CONFIG)


@pytest.fixture()
def spec(config: ExperimentConfig) -> RunSpec:
    """The main run: the default template on the frozen configuration."""
    return build_experiment_matrix(config, [])[0]


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    return tmp_path / "runs"


def _statuses(manifest: pipeline_run.RunManifest) -> dict[str, str]:
    return {record.name: record.status for record in manifest.stages}


# --------------------------------------------------------------------------- #
# Resume
# --------------------------------------------------------------------------- #
def test_resume_reuses_every_verified_stage(
    spec: RunSpec, root: Path
) -> None:
    first_calls: list[str] = []
    first = run_pipeline(spec, registry=fake_registry(first_calls), root=root)
    assert first_calls == list(STAGE_NAMES)
    assert [record.name for record in first.stages] == list(STAGE_NAMES)
    assert set(_statuses(first).values()) == {"ran"}
    manifest_path = root / spec.run_id / "manifest.json"
    assert manifest_path.is_file()

    second_calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(second_calls), root=root)
    assert second_calls == []
    assert set(_statuses(second).values()) == {"reused"}
    assert [record.key for record in second.stages] == [
        record.key for record in first.stages
    ]


@pytest.mark.parametrize("breakage", ["append-byte", "delete"])
def test_broken_artifact_reruns_it_and_every_downstream_stage(
    spec: RunSpec, root: Path, breakage: str
) -> None:
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    regime = next(record for record in first.stages if record.name == "regime")
    corrupt = next(
        artifact
        for artifact in regime.artifacts
        if Path(artifact.path).name == "regime_probabilities.parquet"
    )
    target = REPO_ROOT / corrupt.path
    assert target.is_file()
    if breakage == "append-byte":
        target.write_bytes(target.read_bytes() + b"x")
    else:
        target.unlink()

    calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(calls), root=root)
    # The upstream stages are untouched; regime reruns because its artifact no
    # longer matches, and the dirty rule reruns every dependent even though
    # their own keys did not move.
    assert calls == ["regime", "alpha", "backtest", "evaluate"]
    assert _statuses(second) == {
        "data": "reused",
        "features": "reused",
        "regime": "ran",
        "alpha": "ran",
        "backtest": "ran",
        "evaluate": "ran",
    }
    # The keys themselves are unchanged: only the artifacts had to be rebuilt.
    assert [record.key for record in second.stages] == [
        record.key for record in first.stages
    ]


def test_alpha_config_change_reruns_alpha_and_downstream(
    spec: RunSpec, root: Path
) -> None:
    run_pipeline(spec, registry=fake_registry([]), root=root)

    changed = _change(spec.config, "folds", purge_trading_days=10)
    calls: list[str] = []
    manifest = run_pipeline(
        _respec(spec, changed), registry=fake_registry(calls), root=root
    )
    assert changed.folds.purge_trading_days != spec.config.folds.purge_trading_days
    assert calls == ["alpha", "backtest", "evaluate"]
    assert _statuses(manifest) == {
        "data": "reused",
        "features": "reused",
        "regime": "reused",
        "alpha": "ran",
        "backtest": "ran",
        "evaluate": "ran",
    }


def test_label_bin_change_reruns_the_data_stage(spec: RunSpec, root: Path) -> None:
    """``alpha.label_bins`` rewrites ``labels.parquet``, so ``data`` must rerun.

    The relevance bins of the weekly labels come from ``alpha.label_bins``
    (``data/labels.py``). A ``data`` key that ignored the ``alpha`` section
    would reuse the old labels and let the alpha stage train on stale bins
    without any contract error.
    """
    run_pipeline(spec, registry=fake_registry([]), root=root)

    changed = _change(spec.config, "alpha", label_bins=10, label_range=(0, 9))
    calls: list[str] = []
    manifest = run_pipeline(
        _respec(spec, changed), registry=fake_registry(calls), root=root
    )
    assert changed.alpha.label_bins != spec.config.alpha.label_bins
    assert calls == list(STAGE_NAMES)
    assert set(_statuses(manifest).values()) == {"ran"}


def test_evaluation_change_reruns_only_evaluate(
    spec: RunSpec, root: Path
) -> None:
    run_pipeline(spec, registry=fake_registry([]), root=root)

    bootstrap = replace(
        spec.config.evaluation.bootstrap,
        repetitions=spec.config.evaluation.bootstrap.repetitions + 1,
    )
    changed = replace(
        spec.config,
        evaluation=replace(spec.config.evaluation, bootstrap=bootstrap),
    )
    calls: list[str] = []
    manifest = run_pipeline(
        _respec(spec, changed), registry=fake_registry(calls), root=root
    )
    assert calls == ["evaluate"]
    assert _statuses(manifest) == {
        "data": "reused",
        "features": "reused",
        "regime": "reused",
        "alpha": "reused",
        "backtest": "reused",
        "evaluate": "ran",
    }


def test_no_resume_reruns_every_stage(spec: RunSpec, root: Path) -> None:
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    calls: list[str] = []
    second = run_pipeline(
        spec, resume=False, registry=fake_registry(calls), root=root
    )
    assert calls == list(STAGE_NAMES)
    assert set(_statuses(second).values()) == {"ran"}
    assert [record.key for record in second.stages] == [
        record.key for record in first.stages
    ]


def test_same_size_artifact_corruption_reruns_it_and_downstream(
    spec: RunSpec, root: Path
) -> None:
    """A byte flip that keeps the length is exactly what the hash check is for.

    Every other corruption case changes the file size, so the size comparison
    alone would catch it and a deleted byte-hash check would go unnoticed.
    """
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    alpha = next(record for record in first.stages if record.name == "alpha")
    corrupt = next(
        artifact
        for artifact in alpha.artifacts
        if Path(artifact.path).name == "score_versions.parquet"
    )
    target = REPO_ROOT / corrupt.path
    original = target.read_bytes()
    assert len(original) > 1
    target.write_bytes(b"X" + original[1:])
    # Same length, different bytes: only the content hash can see the damage.
    assert target.stat().st_size == corrupt.byte_size
    assert sha256_file(target) != corrupt.content_hash

    calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(calls), root=root)
    assert calls == ["alpha", "backtest", "evaluate"]
    assert _statuses(second) == {
        "data": "reused",
        "features": "reused",
        "regime": "reused",
        "alpha": "ran",
        "backtest": "ran",
        "evaluate": "ran",
    }
    assert sha256_file(target) == next(
        artifact
        for record in second.stages
        if record.name == "alpha"
        for artifact in record.artifacts
        if Path(artifact.path).name == "score_versions.parquet"
    ).content_hash


@pytest.mark.parametrize("breakage", ["missing", "unparsable"])
def test_reuse_requires_the_persisted_stage_key(
    spec: RunSpec, root: Path, breakage: str
) -> None:
    """Resume and ``verify_manifest`` must agree about ``key.json``.

    Verification always demanded the key payload. Resume did not, so a deleted
    payload left the stage ``reused`` while the run was already broken.
    """
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    regime = next(record for record in first.stages if record.name == "regime")
    payload_path = root / "_stages" / "regime" / regime.key / "key.json"
    assert payload_path.is_file()
    if breakage == "missing":
        payload_path.unlink()
    else:
        payload_path.write_text("{not json", encoding="utf-8")

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any("stage key payload" in failure for failure in report.failures)

    calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(calls), root=root)
    assert calls == ["regime", "alpha", "backtest", "evaluate"]
    assert _statuses(second) == {
        "data": "reused",
        "features": "reused",
        "regime": "ran",
        "alpha": "ran",
        "backtest": "ran",
        "evaluate": "ran",
    }
    # The rerun rewrote the payload, so resume and verification agree again.
    assert verify_manifest(spec.run_id, root=root).ok


def test_reuse_and_verification_agree_on_the_stage_fingerprint(
    spec: RunSpec, root: Path
) -> None:
    """A stage fingerprint that no longer matches its payload is not reused.

    ``stage.json`` records the stage-local config fingerprint, but nothing read
    it: a tampered fingerprint still verified ok. Both sides now compare it
    with the config projection of the sibling ``key.json``, so resume and
    verification cannot start disagreeing.
    """
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    regime = next(record for record in first.stages if record.name == "regime")
    stage_path = root / "_stages" / "regime" / regime.key / "stage.json"
    payload = json.loads(stage_path.read_text(encoding="utf-8"))
    assert payload["config_hash"] == regime.config_hash
    payload["config_hash"] = "0" * 16
    stage_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any(
        "stage fingerprint mismatch" in failure and "regime" in failure
        for failure in report.failures
    )

    calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(calls), root=root)
    # The fingerprint is part of the reuse check, so regime reruns and the
    # dirty rule reruns every dependent stage.
    assert calls == ["regime", "alpha", "backtest", "evaluate"]
    assert _statuses(second) == {
        "data": "reused",
        "features": "reused",
        "regime": "ran",
        "alpha": "ran",
        "backtest": "ran",
        "evaluate": "ran",
    }
    # The rerun rewrote the record, so resume and verification agree again.
    assert verify_manifest(spec.run_id, root=root).ok


@pytest.mark.parametrize("breakage", ["missing", "unparsable"])
def test_reuse_and_verification_agree_on_the_stage_record(
    spec: RunSpec, root: Path, breakage: str
) -> None:
    """A missing or unparsable ``stage.json`` is reported and not reused.

    Resume already required the record to reuse a stage; verification read it
    only when it happened to be there, so a deleted record left the run
    ``ok``. Both sides now fail on the same two states, and the rerun repairs
    the record so the two agree again.
    """
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    regime = next(record for record in first.stages if record.name == "regime")
    stage_path = root / "_stages" / "regime" / regime.key / "stage.json"
    assert stage_path.is_file()
    if breakage == "missing":
        stage_path.unlink()
        assert not stage_path.exists()
    else:
        stage_path.write_text('{"name": "regime", "key"', encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            json.loads(stage_path.read_text(encoding="utf-8"))

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    # One message says which of the two problems it is and where it lives.
    assert any(
        "stage record" in failure and "regime" in failure
        for failure in report.failures
    ), report.failures

    calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(calls), root=root)
    # The record is part of the reuse check, so regime reruns and the dirty
    # rule reruns every dependent stage.
    assert calls == ["regime", "alpha", "backtest", "evaluate"]
    assert _statuses(second) == {
        "data": "reused",
        "features": "reused",
        "regime": "ran",
        "alpha": "ran",
        "backtest": "ran",
        "evaluate": "ran",
    }
    # The rerun rewrote the record, so resume and verification agree again.
    assert verify_manifest(spec.run_id, root=root).ok


def test_verify_manifest_detects_a_tampered_manifest_fingerprint(
    spec: RunSpec, root: Path
) -> None:
    """The manifest carries the same stage fingerprint and is verified too.

    ``stage.json`` is only one of the two places the fingerprint is written:
    the run manifest repeats it for every stage, so a mismatch there must be
    reported as well rather than trusted.
    """
    run_pipeline(spec, registry=fake_registry([]), root=root)
    manifest_path = root / spec.run_id / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = next(
        entry for entry in payload["stages"] if entry["name"] == "regime"
    )
    assert record["config_hash"] != "0" * 16
    record["config_hash"] = "0" * 16
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any(
        "stage fingerprint mismatch" in failure and "regime" in failure
        for failure in report.failures
    )


def _rewrite_manifest(
    root: Path, run_id: str, mutate: Any
) -> None:
    """Apply ``mutate`` to the parsed ``manifest.json`` and write it back."""
    manifest_path = root / run_id / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(payload)
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )


def test_verify_manifest_rejects_an_incomplete_stage_sequence(
    spec: RunSpec, root: Path
) -> None:
    """A manifest missing a whole stage record must not verify.

    Verification only iterated the records still listed, so deleting one --
    the run no longer attests that stage at all -- left ``ok`` true.
    """

    def drop_last_stage(payload: dict[str, Any]) -> None:
        assert payload["stages"][-1]["name"] == STAGE_NAMES[-1]
        payload["stages"].pop()

    run_pipeline(spec, registry=fake_registry([]), root=root)
    _rewrite_manifest(root, spec.run_id, drop_last_stage)

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    stages_failures = [
        failure for failure in report.failures if failure.startswith("stages:")
    ]
    assert stages_failures, report.failures
    # The message names both sequences, so the missing stage is identifiable.
    assert str(list(STAGE_NAMES[:-1])) in stages_failures[0]
    assert str(list(STAGE_NAMES)) in stages_failures[0]


def test_verify_manifest_rejects_a_removed_artifact_entry(
    spec: RunSpec, root: Path
) -> None:
    """One artifact entry dropped from a stage record must not verify.

    The remaining entries hash fine, so only the declared-output comparison can
    see that the stage no longer accounts for every file it must produce.
    """
    missing_name = "score_versions.parquet"

    def drop_artifact(payload: dict[str, Any]) -> None:
        record = next(
            entry for entry in payload["stages"] if entry["name"] == "alpha"
        )
        record["artifacts"] = [
            item
            for item in record["artifacts"]
            if Path(item["path"]).name != missing_name
        ]
        payload["artifacts"] = [
            item
            for item in payload["artifacts"]
            if Path(item["path"]).name != missing_name
        ]

    run_pipeline(spec, registry=fake_registry([]), root=root)
    _rewrite_manifest(root, spec.run_id, drop_artifact)

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any(
        failure.startswith("stage artifacts:")
        and "alpha" in failure
        and missing_name in failure
        for failure in report.failures
    ), report.failures


def test_verify_manifest_rejects_an_artifact_path_that_escapes(
    spec: RunSpec, root: Path
) -> None:
    """A recorded artifact path is untrusted input, not a path to concatenate.

    ``REPO_ROOT / artifact.path`` accepted ``..`` segments, so a manifest could
    point verification at a sibling workspace or at the read-only source data.
    """
    escaped = "../outside.parquet"

    def escape_artifact(payload: dict[str, Any]) -> None:
        record = next(
            entry for entry in payload["stages"] if entry["name"] == "regime"
        )
        original = record["artifacts"][0]["path"]
        record["artifacts"][0]["path"] = escaped
        # The flattened manifest list repeats the same path; keep the two in
        # step so the only reported problem is the escape itself.
        for entry in payload["artifacts"]:
            if entry["path"] == original:
                entry["path"] = escaped
                break
        else:  # pragma: no cover - the flattened list mirrors the records
            raise AssertionError(f"{original} is not in the flattened list")

    run_pipeline(spec, registry=fake_registry([]), root=root)
    _rewrite_manifest(root, spec.run_id, escape_artifact)

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any(
        "escapes the repository" in failure and escaped in failure
        for failure in report.failures
    ), report.failures


@pytest.mark.parametrize("case", ["escapes-repository", "outside-stage-directory"])
def test_reuse_refuses_an_unconfined_stage_artifact_path(
    spec: RunSpec, root: Path, tmp_path: Path, case: str
) -> None:
    """A ``stage.json`` artifact path outside the stage directory is not reused.

    The "outside-stage-directory" case writes a byte-identical copy of the real
    artifact elsewhere in the repository: size and hash both match, so only the
    confinement check can force the rerun. The "escapes-repository" case is the
    plain ``..`` escape, which no stage may follow.
    """
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    regime = next(record for record in first.stages if record.name == "regime")
    artifact = regime.artifacts[0]
    stage_path = root / "_stages" / "regime" / regime.key / "stage.json"
    payload = json.loads(stage_path.read_text(encoding="utf-8"))

    if case == "escapes-repository":
        recorded = "../outside.parquet"
    else:
        source = REPO_ROOT / artifact.path
        stray = tmp_path / "stray" / Path(artifact.path).name
        stray.parent.mkdir(parents=True, exist_ok=True)
        stray.write_bytes(source.read_bytes())
        assert sha256_file(stray) == artifact.content_hash
        recorded = stray.resolve().relative_to(REPO_ROOT).as_posix()

    payload["artifacts"][0]["path"] = recorded
    stage_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )

    calls: list[str] = []
    second = run_pipeline(spec, registry=fake_registry(calls), root=root)
    assert calls == ["regime", "alpha", "backtest", "evaluate"]
    assert _statuses(second)["regime"] == "ran"
    # The rerun rewrote the record with confined paths, so verification passes.
    assert verify_manifest(spec.run_id, root=root).ok


def test_sidecar_provenance_must_match_the_artifact_bytes(
    spec: RunSpec, root: Path
) -> None:
    """A sidecar describing another file's bytes is not adopted.

    ``source_hash`` is copied out of ``<file>.manifest.json`` after the
    *artifact* is hashed, so a sidecar that disagrees about the content would
    attest provenance this run never verified. The stage builder owns the
    sidecar, so the disagreement is produced by the runner itself.
    """
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    data = next(record for record in first.stages if record.name == "data")
    panel = next(
        artifact
        for artifact in data.artifacts
        if Path(artifact.path).name == "panel.parquet"
    )
    # A matching sidecar still supplies the source hash of the panel artifact.
    assert panel.source_hash == SOURCE_HASH
    assert first.source_hash == SOURCE_HASH

    class TamperedSidecar(FakeRunner):
        """A stage builder whose sidecar content hash describes other bytes."""

        def __call__(self, context: StageContext) -> dict[str, Path]:
            outputs = super().__call__(context)
            sidecar = context.directory / "panel.parquet.manifest.json"
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            payload["content_hash"] = "0" * 64
            sidecar.write_text(json.dumps(payload), encoding="utf-8")
            return outputs

    # Force the data stage to rebuild; a reused stage never reads a sidecar.
    (REPO_ROOT / panel.path).write_bytes(b"stale")
    calls: list[str] = []
    registry = fake_registry(calls)
    registry["data"] = TamperedSidecar("data", calls)

    with pytest.raises(PipelineError, match=r"panel\.parquet\.manifest\.json"):
        run_pipeline(spec, registry=registry, root=root)
    assert calls == ["data"]


def test_two_identical_runs_produce_byte_identical_manifests(
    spec: RunSpec, root: Path
) -> None:
    manifest_path = root / spec.run_id / "manifest.json"
    first = run_pipeline(spec, resume=False, registry=fake_registry([]), root=root)
    first_bytes = manifest_path.read_bytes()
    first_hash = verify_manifest(spec.run_id, root=root).manifest_hash

    second = run_pipeline(spec, resume=False, registry=fake_registry([]), root=root)

    # ``created_utc`` is microsecond-precise and the wall clock did move, yet
    # the manifests compare equal: it is excluded from equality and from the
    # serialised form, as is every elapsed-time field.
    assert first.created_utc != second.created_utc
    assert first == second
    assert first.stages == second.stages
    assert b"created_utc" not in first_bytes
    assert b"elapsed_seconds" not in first_bytes
    assert manifest_path.read_bytes() == first_bytes
    assert verify_manifest(spec.run_id, root=root).manifest_hash == first_hash


# --------------------------------------------------------------------------- #
# Manifest and verification
# --------------------------------------------------------------------------- #
def test_manifest_records_every_identity_and_verifies(
    spec: RunSpec, root: Path
) -> None:
    manifest = run_pipeline(spec, registry=fake_registry([]), root=root)
    assert manifest.run_id == spec.run_id
    assert manifest.label == "main"
    assert manifest.kind == "core"
    assert manifest.config_hash == spec.config_hash
    assert manifest.strategy_hash == spec.strategy_hash
    assert manifest.code_hash == stages_module.code_hash()
    assert manifest.source_hash == SOURCE_HASH
    assert len(manifest.artifacts) == sum(
        len(stage.outputs) for stage in STAGES
    )
    for artifact in manifest.artifacts:
        path = REPO_ROOT / artifact.path
        assert path.is_file()
        assert sha256_file(path) == artifact.content_hash
        assert path.stat().st_size == artifact.byte_size

    # The manifest round-trips through its deterministic JSON form.
    restored = pipeline_run.RunManifest.from_dict(
        json.loads((root / spec.run_id / "manifest.json").read_text("utf-8"))
    )
    assert restored == manifest

    report = verify_manifest(spec.run_id, root=root)
    assert report.ok
    assert report.checked == len(manifest.artifacts)
    assert report.failures == ()
    assert len(report.manifest_hash) == 64


def test_verify_manifest_names_a_truncated_artifact(
    spec: RunSpec, root: Path
) -> None:
    manifest = run_pipeline(spec, registry=fake_registry([]), root=root)
    backtest = next(record for record in manifest.stages if record.name == "backtest")
    artifact = next(
        item for item in backtest.artifacts if Path(item.path).name == "daily.parquet"
    )
    target = REPO_ROOT / artifact.path
    target.write_bytes(b"trunc")

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any("daily.parquet" in failure for failure in report.failures)


def test_verify_manifest_reports_a_missing_run(spec: RunSpec, root: Path) -> None:
    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert report.checked == 0
    assert any("missing manifest" in failure for failure in report.failures)


def test_verify_manifest_detects_a_tampered_stage_key(
    spec: RunSpec, root: Path
) -> None:
    manifest = run_pipeline(spec, registry=fake_registry([]), root=root)
    record = manifest.stages[0]
    payload_path = root / "_stages" / record.name / record.key / "key.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["stage"] = "tampered"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_manifest(spec.run_id, root=root)
    assert not report.ok
    assert any(
        "stage key mismatch" in failure and record.name in failure
        for failure in report.failures
    )


def test_shared_stage_records_carry_the_stage_local_fingerprint(
    spec: RunSpec, root: Path
) -> None:
    """Two runs sharing a stage key must stamp it with one fingerprint.

    Stage directories are shared by every run whose stage keys match. A record
    keeping the first runner's *run-level* ``config_hash`` would stamp the
    shared artifacts with a fingerprint the second run does not own. The
    stage-local fingerprint (this stage's ``config_paths`` projection) is the
    same for every sharer by construction.
    """
    bootstrap = replace(
        spec.config.evaluation.bootstrap,
        repetitions=spec.config.evaluation.bootstrap.repetitions + 1,
    )
    changed = replace(
        spec.config,
        evaluation=replace(spec.config.evaluation, bootstrap=bootstrap),
    )
    first = run_pipeline(spec, registry=fake_registry([]), root=root)
    second = run_pipeline(
        _respec(spec, changed), registry=fake_registry([]), root=root
    )
    assert second.config_hash != first.config_hash

    shared = ("data", "features", "regime", "alpha", "backtest")
    for name in shared:
        left = next(record for record in first.stages if record.name == name)
        right = next(record for record in second.stages if record.name == name)
        assert left.key == right.key
        assert (left.status, right.status) == ("ran", "reused")
        assert left.config_hash != ""
        # The stage-level value is not the run-level one ...
        assert left.config_hash != first.config_hash
        # ... and every sharer of the key agrees on it.
        assert left.config_hash == right.config_hash
        for artifact in right.artifacts:
            assert artifact.config_hash == right.config_hash

    first_evaluate = next(
        record for record in first.stages if record.name == "evaluate"
    )
    evaluate = next(record for record in second.stages if record.name == "evaluate")
    assert evaluate.key != first_evaluate.key
    assert evaluate.config_hash != first_evaluate.config_hash
    for artifact in evaluate.artifacts:
        assert artifact.config_hash == evaluate.config_hash


# --------------------------------------------------------------------------- #
# Runner output contract
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing-file", "did not write"),
        ("outside-directory", "must write"),
        ("undeclared-name", "wrong output names"),
    ],
)
def test_runner_output_contract_violations_raise(
    spec: RunSpec, root: Path, tmp_path: Path, case: str, message: str
) -> None:
    declared = stage_definition("features").outputs

    def broken(context: StageContext) -> dict[str, Path]:
        returned: dict[str, Path] = {}
        for name in declared:
            path = context.directory / name
            path.write_text("partial\n", encoding="utf-8")
            returned[name] = path
        if case == "missing-file":
            (context.directory / declared[0]).unlink()
        elif case == "outside-directory":
            returned[declared[0]] = tmp_path / "elsewhere.parquet"
        else:
            returned["scores.parquet"] = context.directory / "scores.parquet"
        return returned

    registry = fake_registry([])
    registry["features"] = broken
    with pytest.raises(PipelineError, match=message):
        run_pipeline(spec, registry=registry, root=root)


# --------------------------------------------------------------------------- #
# Locking
# --------------------------------------------------------------------------- #
def test_freeze_lock_and_verify_lock_detect_a_cost_mutation(
    spec: RunSpec, root: Path
) -> None:
    lock_path = freeze_lock([spec], root=root)
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["runs"][0]["run_id"] == spec.run_id
    assert payload["runs"][0]["strategy_hash"] == spec.strategy_hash
    assert payload["selections"] == {
        "gamma": spec.config.strategy.gamma,
        "rho": spec.config.strategy.rho,
        "selection_source": spec.config.strategy.selection_source,
    }

    verify_lock([spec], root=root)

    mutated = _respec(spec, _change(spec.config, "cost", per_side_rate=0.002))
    assert mutated.run_id != spec.run_id
    with pytest.raises(PipelineLockError, match="does not match"):
        verify_lock([mutated], root=root)


def test_verify_lock_refuses_to_start_without_a_lock(
    spec: RunSpec, tmp_path: Path
) -> None:
    with pytest.raises(PipelineLockError, match="no frozen matrix lock"):
        verify_lock([spec], root=tmp_path / "empty")


def test_verify_lock_detects_tampered_selections(
    spec: RunSpec, root: Path
) -> None:
    lock_path = freeze_lock([spec], root=root)
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["selections"]["gamma"] = float(payload["selections"]["gamma"]) + 1.0
    lock_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PipelineLockError, match="records selections"):
        verify_lock([spec], root=root)


def test_freeze_lock_is_byte_stable(spec: RunSpec, root: Path) -> None:
    """The frozen lock carries no wall clock, so freezing twice is a no-op.

    ``written_utc`` made two freezes of the same matrix differ, which defeats a
    byte comparison: the lock is meant to be the evidence that nothing moved.
    """
    first_path = freeze_lock([spec], root=root)
    first_bytes = first_path.read_bytes()
    assert b"written_utc" not in first_bytes

    second_path = freeze_lock([spec], root=root)
    assert second_path == first_path
    assert second_path.read_bytes() == first_bytes


# --------------------------------------------------------------------------- #
# Adapter wiring: data / features / regime / alpha (call sequence only)
# --------------------------------------------------------------------------- #
def _write_frame(path: Path, frame: pl.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path


def _context(
    directory: Path,
    config: ExperimentConfig,
    upstream: dict[str, dict[str, Path]],
    *,
    template: pipeline_run.StrategyTemplate | None = None,
) -> StageContext:
    directory.mkdir(parents=True, exist_ok=True)
    spec = pipeline_run._make_spec(
        label="adapter",
        kind="core",
        dimension=None,
        config=config,
        template=pipeline_run.StrategyTemplate() if template is None else template,
        overlay=None,
        changed_paths=(),
    )
    return StageContext(
        run_id=spec.run_id,
        config=config,
        template=spec.template,
        directory=directory,
        upstream=upstream,
    )


def test_data_adapter_calls_panel_calendar_and_stage1(
    spec: RunSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cvar_portfolio.data import calendar as calendar_module
    from cvar_portfolio.data import labels as labels_module
    from cvar_portfolio.data import panel as panel_module

    source = tmp_path / "source.parquet"
    source.write_bytes(b"not read: build_daily_panel is patched")
    config = replace(spec.config, data=replace(spec.config.data, source_path=str(source)))
    calls: list[tuple[Any, ...]] = []

    def fake_panel(source_path: Path, output: Path, cfg: ExperimentConfig) -> Any:
        calls.append(("build_daily_panel", Path(source_path), Path(output), cfg))
        pl.DataFrame({"trade_date": [dt.date(2024, 1, 2)]}).write_parquet(output)
        return SimpleNamespace(source_hash=SOURCE_HASH)

    def fake_calendar(dates: pl.Series) -> pl.DataFrame:
        calls.append(("build_trading_calendar", dates))
        return pl.DataFrame({"trade_date": dates.to_list(), "week_id": [1]})

    def fake_stage1(
        panel_path: Path,
        calendar_path: Path,
        directory: Path,
        cfg: ExperimentConfig,
        *,
        source_hash: str,
        write_labels: bool,
    ) -> None:
        calls.append(
            (
                "build_stage1_artifacts",
                Path(panel_path),
                Path(calendar_path),
                Path(directory),
                cfg,
                source_hash,
                write_labels,
            )
        )
        _write_frame(
            directory / "universe" / "weekly_universe.parquet",
            pl.DataFrame({"signal_date": [dt.date(2024, 1, 2)]}),
        )
        _write_frame(
            directory / "labels" / "weekly_labels.parquet",
            pl.DataFrame({"signal_date": [dt.date(2024, 1, 2)]}),
        )

    monkeypatch.setattr(panel_module, "build_daily_panel", fake_panel)
    monkeypatch.setattr(calendar_module, "build_trading_calendar", fake_calendar)
    monkeypatch.setattr(labels_module, "build_stage1_artifacts", fake_stage1)

    context = _context(tmp_path / "data", config, {})
    outputs = stages_module.run_data_stage(context)

    assert [call[0] for call in calls] == [
        "build_daily_panel",
        "build_trading_calendar",
        "build_stage1_artifacts",
    ]
    _, panel_source, panel_output, panel_config = calls[0]
    assert panel_source == source
    assert panel_output == context.directory / "panel.parquet"
    assert panel_config is config
    assert calls[1][1].to_list() == [dt.date(2024, 1, 2)]
    _, panel_input, calendar_input, directory, stage1_config, source_hash, labels = calls[2]
    assert panel_input == context.directory / "panel.parquet"
    assert calendar_input == context.directory / "calendar.parquet"
    assert directory == context.directory
    assert stage1_config is config
    assert source_hash == SOURCE_HASH
    assert labels is True

    assert set(outputs) == set(stage_definition("data").outputs)
    for name in stage_definition("data").outputs:
        assert outputs[name] == context.directory / name
        assert outputs[name].is_file()


def test_features_adapter_calls_market_then_stock(
    spec: RunSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cvar_portfolio.features import market as market_module
    from cvar_portfolio.features import stock as stock_module

    upstream_dir = tmp_path / "upstream" / "data"
    panel = _write_frame(
        upstream_dir / "panel.parquet",
        pl.DataFrame({"ts_code": ["AAA"], "trade_date": [dt.date(2024, 1, 2)]}),
    )
    universe = _write_frame(
        upstream_dir / "universe.parquet",
        pl.DataFrame({"signal_date": [dt.date(2024, 1, 2)], "ts_code": ["AAA"]}),
    )
    calls: list[tuple[Any, ...]] = []

    def fake_market(
        panel_frame: pl.LazyFrame, universes: pl.DataFrame
    ) -> pl.DataFrame:
        calls.append(("build_weekly_market_features", panel_frame, universes))
        return pl.DataFrame({"signal_date": [dt.date(2024, 1, 2)], "adv": [1.0]})

    def fake_stock(
        panel_frame: pl.LazyFrame,
        universes: pl.DataFrame,
        cfg: ExperimentConfig,
        regime_probs: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        calls.append(
            (
                "build_weekly_stock_features",
                panel_frame,
                universes,
                cfg,
                regime_probs,
            )
        )
        return pl.DataFrame({"signal_date": [dt.date(2024, 1, 2)], "ret_20": [0.1]})

    monkeypatch.setattr(market_module, "build_weekly_market_features", fake_market)
    monkeypatch.setattr(stock_module, "build_weekly_stock_features", fake_stock)

    context = _context(
        tmp_path / "features",
        spec.config,
        {"data": {"panel.parquet": panel, "universe.parquet": universe}},
    )
    outputs = stages_module.run_features_stage(context)

    assert [call[0] for call in calls] == [
        "build_weekly_market_features",
        "build_weekly_stock_features",
    ]
    for call in calls:
        assert isinstance(call[1], pl.LazyFrame)
        assert isinstance(call[2], pl.DataFrame)
    assert calls[1][3] is spec.config
    assert calls[1][4] is None
    assert set(outputs) == set(stage_definition("features").outputs)
    for name in stage_definition("features").outputs:
        assert outputs[name].is_file()


def test_regime_adapter_calls_the_walkforward_on_signal_dates(
    spec: RunSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cvar_portfolio.regime import walkforward as regime_module

    market = _write_frame(
        tmp_path / "upstream" / "features" / "market_features.parquet",
        pl.DataFrame({"signal_date": [dt.date(2024, 1, 5), dt.date(2024, 1, 12)]}),
    )
    calls: list[tuple[Any, ...]] = []

    def fake_walkforward(
        features: pl.DataFrame, schedule: pl.DataFrame, cfg: ExperimentConfig
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        calls.append(("run_regime_walkforward", features, schedule, cfg))
        return (
            pl.DataFrame({"signal_date": schedule["signal_date"].to_list()}),
            pl.DataFrame({"model_id": ["hmm_v1"]}),
        )

    monkeypatch.setattr(regime_module, "run_regime_walkforward", fake_walkforward)

    context = _context(
        tmp_path / "regime",
        spec.config,
        {"features": {"market_features.parquet": market}},
    )
    outputs = stages_module.run_regime_stage(context)

    assert [call[0] for call in calls] == ["run_regime_walkforward"]
    _, features, schedule, cfg = calls[0]
    assert features.equals(pl.read_parquet(market))
    assert schedule.equals(features.select("signal_date"))
    assert cfg is spec.config
    assert set(outputs) == set(stage_definition("regime").outputs)
    for name in stage_definition("regime").outputs:
        assert outputs[name].is_file()


def test_alpha_adapter_orders_roles_and_writes_the_model_map(
    spec: RunSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cvar_portfolio.alpha import dataset as dataset_module
    from cvar_portfolio.alpha import factors as factors_module
    from cvar_portfolio.alpha import walkforward as walkforward_module
    from cvar_portfolio.alpha.walkforward import (
        GROUP_DIAGNOSTIC_COLUMNS,
        VERSION_COLUMNS,
        AlphaModelSpec,
    )

    upstream = tmp_path / "upstream"
    features = _write_frame(
        upstream / "features" / "stock_features.parquet",
        pl.DataFrame({"signal_date": [dt.date(2024, 1, 5)]}),
    )
    labels = _write_frame(
        upstream / "data" / "labels.parquet",
        pl.DataFrame({"signal_date": [dt.date(2024, 1, 5)]}),
    )
    universe = _write_frame(
        upstream / "data" / "universe.parquet",
        pl.DataFrame({"signal_date": [dt.date(2024, 1, 5)]}),
    )
    regime = _write_frame(
        upstream / "regime" / "regime_probabilities.parquet",
        pl.DataFrame({"signal_date": [dt.date(2024, 1, 5)]}),
    )
    calendar = _write_frame(
        upstream / "data" / "calendar.parquet",
        pl.DataFrame({"trade_date": [dt.date(2024, 1, 5)]}),
    )

    dataset = SimpleNamespace(name="dataset")
    folds = ["fold-sentinel"]
    calls: list[tuple[Any, ...]] = []
    main_spec = AlphaModelSpec.from_config(spec.config, role="main")
    ablation_spec = AlphaModelSpec.from_config(spec.config, role="ablation")

    def fake_dataset(
        stock: pl.DataFrame,
        label_frame: pl.DataFrame,
        regime_frame: pl.DataFrame,
        universe_frame: pl.DataFrame,
        cfg: ExperimentConfig,
    ) -> Any:
        calls.append(
            (
                "build_alpha_dataset",
                stock,
                label_frame,
                regime_frame,
                universe_frame,
                cfg,
            )
        )
        return dataset

    def fake_folds(calendar_frame: pl.DataFrame, cfg: ExperimentConfig) -> Any:
        calls.append(("make_annual_folds", calendar_frame, cfg))
        return folds

    def score_rows(model_id: str, fold: str) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "signal_date": ["2024-01-05"],
                "ts_code": ["AAA"],
                "raw_score": [1.0],
                "score_percentile": [1.0],
                "model_id": [model_id],
                "model_version": [f"{model_id}-{fold}"],
                "fold": [fold],
            }
        )

    def fake_walkforward(
        data: Any, fold_list: Any, model_spec: Any
    ) -> Any:
        calls.append(("run_alpha_walkforward", data, fold_list, model_spec))
        return SimpleNamespace(
            scores=score_rows(model_spec.model_id, "validation"),
            versions=pl.DataFrame(
                {name: [f"{name}-walkforward"] for name in VERSION_COLUMNS}
            ),
            group_diagnostics=pl.DataFrame(
                {name: [f"{name}-walkforward"] for name in GROUP_DIAGNOSTIC_COLUMNS}
            ),
        )

    def fake_final_test(
        data: Any,
        model_spec: Any,
        *,
        start: dt.date,
        end: dt.date,
        allow_final_test: bool = False,
    ) -> Any:
        calls.append(
            ("run_alpha_final_test", data, model_spec, start, end, allow_final_test)
        )
        return SimpleNamespace(
            scores=score_rows(model_spec.model_id, "final_test"),
            versions=pl.DataFrame(
                {name: [f"{name}-final"] for name in VERSION_COLUMNS}
            ),
            group_diagnostics=pl.DataFrame(
                {name: [f"{name}-final"] for name in GROUP_DIAGNOSTIC_COLUMNS}
            ),
        )

    class FakeFactorModel:
        def __init__(self, cfg: ExperimentConfig) -> None:
            self.config = cfg
            self.fitted = False

        def fit(self, data: Any) -> "FakeFactorModel":
            self.fitted = data is dataset
            return self

        def score(self, data: Any) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "signal_date": ["2024-01-05"],
                    "ts_code": ["AAA"],
                    "raw_score": [1.0],
                    "score_percentile": [1.0],
                    "model_id": [FACTOR_MODEL_ID],
                }
            )

    monkeypatch.setattr(dataset_module, "build_alpha_dataset", fake_dataset)
    monkeypatch.setattr(dataset_module, "make_annual_folds", fake_folds)
    monkeypatch.setattr(
        walkforward_module, "run_alpha_walkforward", fake_walkforward
    )
    monkeypatch.setattr(
        walkforward_module, "run_alpha_final_test", fake_final_test
    )
    monkeypatch.setattr(factors_module, "FixedFactorModel", FakeFactorModel)

    context = _context(
        tmp_path / "alpha",
        spec.config,
        {
            "features": {"stock_features.parquet": features},
            "data": {
                "labels.parquet": labels,
                "universe.parquet": universe,
                "calendar.parquet": calendar,
            },
            "regime": {"regime_probabilities.parquet": regime},
        },
    )
    outputs = stages_module.run_alpha_stage(context)

    # One dataset build, one fold schedule, then walk-forward + final test per
    # role, in ("main", "ablation") order and always with the locked window.
    assert [call[0] for call in calls] == [
        "build_alpha_dataset",
        "make_annual_folds",
        "run_alpha_walkforward",
        "run_alpha_final_test",
        "run_alpha_walkforward",
        "run_alpha_final_test",
    ]
    dataset_call = calls[0]
    assert dataset_call[1].equals(pl.read_parquet(features))
    assert dataset_call[2].equals(pl.read_parquet(labels))
    assert dataset_call[3].equals(pl.read_parquet(regime))
    assert dataset_call[4].equals(pl.read_parquet(universe))
    assert dataset_call[5] is spec.config
    assert calls[1][2] is spec.config
    assert calls[2][1] is dataset and calls[2][2] is folds
    assert calls[2][3].model == main_spec.model
    assert calls[3][2].model == main_spec.model
    assert calls[3][3:] == (
        spec.config.folds.final_test_start,
        spec.config.folds.final_test_end,
        True,
    )
    assert calls[4][3].model == ablation_spec.model
    assert calls[5][2].model == ablation_spec.model

    models = json.loads(
        (context.directory / "alpha_models.json").read_text(encoding="utf-8")
    )
    assert models == {
        main_spec.model: main_spec.model_id,
        ablation_spec.model: ablation_spec.model_id,
    }
    scores = pl.read_parquet(outputs["scores.parquet"])
    assert set(scores["model_id"].to_list()) == {
        main_spec.model_id,
        ablation_spec.model_id,
        FACTOR_MODEL_ID,
    }
    assert "fixed_factor" in set(scores["fold"].to_list())
    assert pl.read_parquet(outputs["score_versions.parquet"]).height == 4
    assert pl.read_parquet(outputs["score_groups.parquet"]).height == 4


# --------------------------------------------------------------------------- #
# Adapter end to end: backtest and evaluate on the fixture frames
# --------------------------------------------------------------------------- #
@pytest.fixture()
def fixture_config() -> ExperimentConfig:
    """Fixture-sized configuration: two candidates, full turnover headroom.

    The adapter window starts at the fixture's first *valued* day, so the first
    in-window signal is 2024-01-12 and the CVaR calibration window can only read
    the four reference observations of 2024-01-08..11 before the month anchor;
    the scenario count is therefore four. This is a test-local variant;
    ``configs/`` is untouched.
    """
    import backtest_fixtures as fx

    base = fx.backtest_config(base=load_config(MAIN_CONFIG))
    first_fold = replace(
        base.folds.definitions[0], validate_start=fx.WINDOW_START
    )
    folds = replace(
        base.folds, definitions=(first_fold, *base.folds.definitions[1:])
    )
    return replace(
        base,
        folds=folds,
        cvar=replace(base.cvar, scenarios=4),
        candidates=replace(base.candidates, count=2),
        turnover=replace(base.turnover, cap=1.0),
    )


def _backtest_upstream(
    root: Path, models: dict[str, str] | None = None
) -> dict[str, dict[str, Path]]:
    import backtest_fixtures as fx

    fixed = fx.scores().with_columns(
        pl.lit(FACTOR_MODEL_ID).alias("model_id")
    )
    scores = pl.concat([fx.scores(), fixed])
    recorded = (
        {"lambdarank": fx.MODEL, "regression": "regression_top"}
        if models is None
        else models
    )
    models_path = root / "alpha" / "alpha_models.json"
    models_path.parent.mkdir(parents=True, exist_ok=True)
    models_path.write_text(json.dumps(recorded), encoding="utf-8")
    return {
        "data": {
            "panel.parquet": _write_frame(root / "data" / "panel.parquet", fx.panel()),
            "calendar.parquet": _write_frame(
                root / "data" / "calendar.parquet", fx.calendar()
            ),
            "universe.parquet": _write_frame(
                root / "data" / "universe.parquet", fx.universes()
            ),
        },
        "alpha": {
            "scores.parquet": _write_frame(root / "alpha" / "scores.parquet", scores),
            "alpha_models.json": models_path,
        },
        "regime": {
            "regime_probabilities.parquet": _write_frame(
                root / "regime" / "regime_probabilities.parquet", fx.regime()
            )
        },
    }


@pytest.fixture()
def backtest_run(
    tmp_path: Path, fixture_config: ExperimentConfig
) -> tuple[StageContext, dict[str, Path]]:
    upstream = _backtest_upstream(tmp_path / "upstream")
    context = _context(tmp_path / "backtest", fixture_config, upstream)
    outputs = stages_module.run_backtest_stage(context)
    return context, dict(outputs)


def test_backtest_adapter_runs_end_to_end(
    backtest_run: tuple[StageContext, dict[str, Path]],
) -> None:
    import backtest_fixtures as fx

    context, outputs = backtest_run
    assert set(outputs) == set(stage_definition("backtest").outputs)
    daily = pl.read_parquet(outputs["daily.parquet"])
    targets = pl.read_parquet(outputs["targets.parquet"])
    actuals = pl.read_parquet(outputs["actuals.parquet"])
    assert daily.height > 0
    assert {"trade_date", "nav", "daily_return"} <= set(daily.columns)
    assert daily["trade_date"].min() >= fx.WINDOW_START
    # The last signal executes on the following Monday, which closes the run.
    assert daily["trade_date"].max() <= fx.FINAL_EXEC
    assert daily["nav"].min() > 0.0
    assert targets.height > 0
    assert {"signal_date", "ts_code", "target_weight", "solver_status"} <= set(
        targets.columns
    )
    assert actuals.height > 0
    # The adapters stamp their run id on the strategy name.
    assert context.template.alpha_source == "lambdarank"


def test_backtest_rejects_an_alpha_source_absent_from_the_model_map(
    tmp_path: Path, fixture_config: ExperimentConfig
) -> None:
    """An unrecorded ``alpha_source`` must fail, naming the model map."""
    upstream = _backtest_upstream(
        tmp_path / "upstream", models={"lambdarank": "ridge_top"}
    )
    template = replace(
        pipeline_run.StrategyTemplate(), alpha_source="regression"
    )
    context = _context(
        tmp_path / "backtest", fixture_config, upstream, template=template
    )
    with pytest.raises(PipelineError, match="alpha_models.json"):
        stages_module.run_backtest_stage(context)


#: Signal date whose regime state the evaluate test rewrites to ``stress``.
STRESS_SIGNAL = dt.date(2024, 1, 12)


def _stress_regime(path: Path) -> Path:
    """Copy of the fixture regime with :data:`STRESS_SIGNAL` marked ``stress``."""
    frame = pl.read_parquet(path).with_columns(
        pl.when(pl.col("signal_date") == STRESS_SIGNAL)
        .then(pl.lit("stress"))
        .otherwise(pl.lit("normal"))
        .alias("state")
    )
    return _write_frame(path.with_name("stress_regime_probabilities.parquet"), frame)


def test_evaluate_adapter_runs_end_to_end(
    tmp_path: Path,
    backtest_run: tuple[StageContext, dict[str, Path]],
) -> None:
    backtest_context, backtest_outputs = backtest_run
    upstream = {
        "backtest": backtest_outputs,
        "data": {
            "calendar.parquet": backtest_context.upstream["data"]["calendar.parquet"]
        },
        "regime": {
            # One stress signal date, carried forward over the following week.
            "regime_probabilities.parquet": _stress_regime(
                backtest_context.upstream["regime"]["regime_probabilities.parquet"]
            )
        },
    }
    context = _context(tmp_path / "evaluate", backtest_context.config, upstream)
    outputs = stages_module.run_evaluate_stage(context)

    metrics = json.loads(outputs["metrics.json"].read_text(encoding="utf-8"))
    assert metrics
    assert metrics["n_days"] > 0
    assert metrics["n_weeks"] > 0
    # The regime state reaches the metric set, so the four stress figures are
    # numbers rather than None ...
    stress = (
        metrics["stress_cvar"],
        metrics["stress_max_drawdown"],
        metrics["stress_volatility"],
        metrics["stress_loss_day_ratio"],
    )
    assert all(isinstance(value, float) for value in stress), stress
    assert all(math.isfinite(value) for value in stress), stress
    # ... and the realised layer is measured once a full CVaR window exists.
    assert metrics["realized_layer_measured"] is True
    weekly = pl.read_parquet(outputs["weekly.parquet"])
    assert weekly.height > 0
    assert "week_return" in weekly.columns
    assert set(outputs) == set(stage_definition("evaluate").outputs)


def test_evaluate_actual_layer_uses_execution_dates(
    tmp_path: Path,
    backtest_run: tuple[StageContext, dict[str, Path]],
) -> None:
    """The attested ``metrics.json`` dates the actual layer by execution.

    The audit table is keyed by ``signal_date`` but ``actual_violation`` is
    measured when the target is filled, on the next trading day. A row dated
    after the last valued day can therefore never be executed inside the run:
    measured on the signal date it counts as one more violation, measured on
    the execution day it is dropped. The stage must report the second, so
    ``metrics.json`` agrees with the report tables recomputed in fix round 1.
    """
    from cvar_portfolio.evaluation.metrics import (
        audit_by_execution_date,
        build_weekly_returns,
        compute_metrics,
    )

    backtest_context, backtest_outputs = backtest_run
    audit = pl.read_parquet(backtest_outputs["cvar_audit.parquet"])
    daily = pl.read_parquet(backtest_outputs["daily.parquet"])
    # One signal dated after the last valued day: its execution day cannot be
    # resolved on the run's own grid, so it belongs to no execution window.
    extra_signal = daily["trade_date"].max() + dt.timedelta(days=1)
    assert extra_signal > audit["signal_date"].max()
    extra = audit.tail(1).with_columns(
        pl.lit(extra_signal).alias("signal_date"),
        pl.lit(0.0).alias("target_violation"),
        pl.lit(1.0).alias("actual_violation"),
    )
    patched = pl.concat([audit, extra])
    patched_path = _write_frame(
        tmp_path / "patched-audit" / "cvar_audit.parquet", patched
    )

    upstream = {
        "backtest": {**backtest_outputs, "cvar_audit.parquet": patched_path},
        "data": {
            "calendar.parquet": backtest_context.upstream["data"]["calendar.parquet"]
        },
        "regime": {
            "regime_probabilities.parquet": _stress_regime(
                backtest_context.upstream["regime"]["regime_probabilities.parquet"]
            )
        },
    }
    context = _context(
        tmp_path / "evaluate-execution", backtest_context.config, upstream
    )
    outputs = stages_module.run_evaluate_stage(context)
    metrics = json.loads(outputs["metrics.json"].read_text(encoding="utf-8"))

    # Both expectations go through the same ``compute_metrics`` call the stage
    # makes; only the actual audit differs.
    calendar = pl.read_parquet(
        backtest_context.upstream["data"]["calendar.parquet"]
    )
    weekly = build_weekly_returns(daily, calendar)
    start, end = daily["trade_date"].min(), daily["trade_date"].max()
    shared = {
        "risk_free": backtest_context.config.evaluation.risk_free_rate,
        "cvar_alpha": backtest_context.config.cvar.alpha,
        "cvar_window": backtest_context.config.cvar.scenarios,
        "audit": patched,
        "targets": pl.read_parquet(backtest_outputs["targets.parquet"]),
        "actuals": pl.read_parquet(backtest_outputs["actuals.parquet"]),
        "trades": pl.read_parquet(backtest_outputs["trades.parquet"]),
        "solves": pl.read_parquet(backtest_outputs["solves.parquet"]),
    }
    signal_dated = compute_metrics(daily, weekly, actual_audit=None, **shared)
    executed = audit_by_execution_date(patched, daily, start, end)
    execution_dated = compute_metrics(daily, weekly, actual_audit=executed, **shared)

    # The appended row is excluded from the actual layer, so the signal-dated
    # layer carries one more violation than the execution-dated one.
    assert extra_signal in patched["signal_date"].to_list()
    assert extra_signal not in executed["signal_date"].to_list()
    assert (
        signal_dated.actual_violation_frequency
        != execution_dated.actual_violation_frequency
    )
    assert signal_dated.actual_violation_max == pytest.approx(1.0)
    # The stored metric set reports the execution-dated layer, not the one the
    # signal-date join would produce.
    for field in (
        "actual_violation_frequency",
        "actual_violation_mean",
        "actual_violation_max",
    ):
        assert metrics[field] == getattr(execution_dated, field), field
    assert metrics["actual_violation_frequency"] != pytest.approx(
        signal_dated.actual_violation_frequency
    )


def test_evaluate_rejects_a_regime_artifact_without_the_state_column(
    tmp_path: Path,
    backtest_run: tuple[StageContext, dict[str, Path]],
) -> None:
    """A regime artifact missing ``state`` fails as a stage error, not polars'.

    The shared fixture frame is the real stage-2 shape -- probabilities only, no
    state column -- so it is the artifact defect under test rather than a
    weakened fixture: the missing column must surface as a
    :class:`PipelineError` naming the artifact.
    """
    backtest_context, backtest_outputs = backtest_run
    regime_path = backtest_context.upstream["regime"][
        "regime_probabilities.parquet"
    ]
    assert "state" not in pl.read_parquet(regime_path).columns
    upstream = {
        "backtest": backtest_outputs,
        "data": {
            "calendar.parquet": backtest_context.upstream["data"]["calendar.parquet"]
        },
        "regime": {"regime_probabilities.parquet": regime_path},
    }
    context = _context(
        tmp_path / "evaluate-without-state", backtest_context.config, upstream
    )

    with pytest.raises(
        PipelineError, match=r"regime_probabilities\.parquet"
    ) as failure:
        stages_module.run_evaluate_stage(context)

    assert "lacks the state column" in str(failure.value)
