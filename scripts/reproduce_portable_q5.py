"""核验并接续用户提供的冻结 Q5 复现包；不改包、不安装依赖。"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
from hashlib import file_digest, sha256
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import traceback
import zipfile

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
DEPENDENCIES = ("numpy", "pandas", "scipy", "clarabel", "lightgbm", "xgboost",
                "polars", "openpyxl", "torch", "threadpoolctl")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stage_bundle(archive):
    fingerprint = digest(archive)
    destination = REPO / "artifacts" / "portable-q5" / fingerprint[:12] / "bundle"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("压缩包包含重复路径")
        for entry in bundle.infolist():
            path = PurePosixPath(entry.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                    or ":" in entry.filename or not path.parts
                    or path.parts[0] != "portable-q5-ensemble"
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError(f"不安全的压缩包路径: {entry.filename}")
            target = destination.joinpath(*path.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("解压路径越界")
        manifest = json.loads(bundle.read("portable-q5-ensemble/configs/files.sha256.json"))
        for name, expected in manifest.items():
            content = bundle.read("portable-q5-ensemble/" + name)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"包内指纹不一致: {name}")
        # 已存在文件必须逐字节一致；从不覆盖被修改的现场。
        for entry in bundle.infolist():
            target = destination.joinpath(*PurePosixPath(entry.filename).parts)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            content = bundle.read(entry)
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError(f"已有提取文件被修改: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(content)
    root = destination / "portable-q5-ensemble"
    sources = list((root / "q5risk").glob("*.py"))
    for source in sources:
        ast.parse(source.read_bytes(), filename=str(source))
    return root, {"archive_sha256": fingerprint, "verified_files": len(manifest),
                  "syntax_checked_files": len(sources)}


def available_memory():
    try:
        import psutil
        memory = psutil.virtual_memory()
        return {"total_gib": memory.total / 2**30, "available_gib": memory.available / 2**30}
    except ImportError:
        return {"total_gib": None, "available_gib": None}


def preflight(args, root, evidence):
    cfg = json.loads((root / "configs/strategy.json").read_text(encoding="utf-8"))
    pins = dict(line.strip().split("==") for line in
                (root / "requirements.txt").read_text().splitlines() if "==" in line)
    pins["torch"] = "2.8.0"
    dependencies = {}
    blockers = []
    for name in DEPENDENCIES:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
            blockers.append(f"缺少依赖: {name}")
        dependencies[name] = {"installed": version, "reference": pins.get(name),
                              "matches_reference": version == pins.get(name) if name in pins else None}
    inputs = {}
    for name, path, key in (
        ("stocks", args.stocks, "stocks_" + args.stocks.suffix[1:].lower()),
        ("quotes", args.quotes, "stocks_parquet" if args.parquet_quotes else "stocks_csv"),
        ("benchmark", args.benchmark, "benchmark_xlsx"),
        ("treasury", args.treasury, "treasury_csv"),
    ):
        item = {"path": str(path) if path else None, "exists": bool(path and path.is_file()),
                "expected_sha256": cfg["inputs"].get(key)}
        if item["exists"]:
            item["sha256"] = digest(path)
            item["matches_reference"] = item["sha256"] == item["expected_sha256"]
            if not item["matches_reference"]:
                blockers.append(f"严格复现输入指纹不符: {name}")
        else:
            blockers.append(f"缺少输入文件: {name}")
        inputs[name] = item
    memory = available_memory()
    if memory["available_gib"] is None or memory["available_gib"] < 4:
        blockers.append("完整回放需要先释放内存：启动保守门槛为可用 4 GiB；不是实测峰值")
    result = dict(evidence, time=datetime.now().astimezone().isoformat(), python=sys.executable,
                  python_version=sys.version, bundle=str(root), dependencies=dependencies,
                  inputs=inputs, memory=memory, blockers=blockers,
                  mode="local_parquet_quotes" if args.parquet_quotes else "original_csv_strict",
                  ready_for_replay=not blockers, historical_metrics_reproduced=False)
    if inputs["stocks"]["exists"] and args.stocks.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(args.stocks)
            result["parquet_metadata"] = {"rows": parquet.metadata.num_rows,
                                           "columns": parquet.schema_arrow.names}
            required = {"ts_code", "trade_date", "open", "high", "low", "close",
                        "volume", "amt", "pct_chg", "vwap", "turn"}
            missing = sorted(required - set(parquet.schema_arrow.names))
            if missing:
                blockers.append(f"股票字段缺失: {missing}")
                result["ready_for_replay"] = False
        except ImportError:
            result["parquet_metadata"] = "未读取：缺少可选 pyarrow"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=WORKSPACE / "portable-q5-ensemble.zip")
    parser.add_argument("--stocks", type=Path, default=WORKSPACE / "数据/A股数据集.parquet")
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--treasury", type=Path)
    parser.add_argument("--parquet-quotes", action="store_true",
                        help="以股票Parquet读取成交字段；不是原CSV逐字节严格复现")
    parser.add_argument("--replay", action="store_true", help="前置通过后执行原包严格回放")
    parser.add_argument("--model", choices=("ensemble", "mlp"), default="ensemble")
    args = parser.parse_args()
    root, evidence = stage_bundle(args.archive)
    if args.benchmark is None and (WORKSPACE / "数据/01_A500_Index_Daily.xlsx").is_file():
        args.benchmark = WORKSPACE / "数据/01_A500_Index_Daily.xlsx"
    if args.parquet_quotes:
        if args.quotes is not None or args.stocks.suffix.lower() != ".parquet":
            parser.error("--parquet-quotes 要求 --stocks 为Parquet且不再提供 --quotes")
        args.quotes = args.stocks
    if args.treasury is None and (root / "treasury_levels.csv").is_file():
        args.treasury = root / "treasury_levels.csv"
    run = root.parents[1] / ("check-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", POLARS_MAX_THREADS="4",
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    try:
        report = preflight(args, root, evidence)
        dump(run / "preflight.json", report)
        with (run / "verify.log").open("w", encoding="utf-8") as log:
            verified = subprocess.run([sys.executable, "-B", "-m", "q5risk", "verify"],
                                      cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        report["package_verify_exit_code"] = verified.returncode
        if verified.returncode:
            report["blockers"].append("原包 verify 命令失败，见 verify.log")
            report["ready_for_replay"] = False
        dump(run / "preflight.json", report)
        print(json.dumps({"evidence_directory": str(run), **report}, ensure_ascii=False, indent=2))
        if not args.replay:
            return 0
        if not report["ready_for_replay"]:
            dump(run / "progress.json", {"status": "blocked_before_replay", "blockers": report["blockers"],
                                         "replay_started": False})
            return 2
        output = run / "results"
        if args.parquet_quotes:
            command = [sys.executable, "-B", str(REPO / "scripts/replay_portable_q5_parquet.py"),
                       "--bundle", str(root), "--model", args.model]
        else:
            command = [sys.executable, "-B", "-m", "q5risk", "replay", "--strict", "--model", args.model]
        for name in ("stocks", "quotes", "benchmark", "treasury"):
            command.extend(["--" + name, str(getattr(args, name).resolve())])
        command.extend(["--output", str(output)])
        dump(run / "command.json", command)
        dump(run / "progress.json", {"status": "running", "parent_pid": os.getpid()})
        with (run / "replay.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        dump(run / "progress.json", {"status": "completed" if completed.returncode == 0 else "failed",
                                     "exit_code": completed.returncode})
        if completed.returncode:
            raise RuntimeError(f"回放失败，现场保留于 {run}")
        report["historical_metrics_reproduced"] = not args.parquet_quotes
        report["local_replay_completed"] = True
        dump(run / "preflight.json", report)
        print(f"回放完成（{report['mode']}）: {output}")
        return 0
    except BaseException:
        (run / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
