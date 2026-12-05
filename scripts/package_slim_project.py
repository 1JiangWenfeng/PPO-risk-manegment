"""Export only current code, core data and retained model parameters."""
from pathlib import Path
from datetime import datetime
import hashlib, json, shutil, subprocess, time, zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/releases/20261128-slim'
DEST = OUT / '多资产风险管理_代码数据模型'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    assert not DEST.exists(), 'Never overwrite an existing export'
    DEST.mkdir(parents=True)
    entries = []

    def copy(src, relative, kind):
        assert src.is_file(), str(src)
        target = DEST / relative
        assert target.resolve().is_relative_to(DEST.resolve())
        assert not target.exists(), relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        digest = sha(src)
        assert sha(target) == digest
        entries.append(dict(path=relative, source=str(src), kind=kind,
                            bytes=target.stat().st_size, sha256=digest))

    for folder, suffixes in [('src', {'.py', '.json', '.yaml', '.yml'}),
                             ('scripts', {'.py', '.ps1', '.sh'}),
                             ('configs', {'.json', '.yaml', '.yml'})]:
        for src in sorted((ROOT / folder).rglob('*')):
            if src.is_file() and '__pycache__' not in src.parts and src.suffix.lower() in suffixes:
                copy(src, src.relative_to(ROOT).as_posix(), 'code')
    bundle = ROOT / 'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'
    for src in sorted(bundle.rglob('*.py')):
        if '__pycache__' not in src.parts:
            copy(src, 'vendor/q5/' + src.relative_to(bundle).as_posix(), 'code')
    # The export has no prose README; source project metadata otherwise stays intact.
    text = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    (DEST / 'pyproject.toml').write_text(text.replace('readme = "README.md"\n', ''), encoding='utf-8')
    for name in ['A股数据集.parquet', '02_国债资产.zip', '03_黄金资产.zip']:
        copy(ROOT.parent / '数据' / name, 'data/raw/' + name, 'raw_data')

    forward = ROOT / 'artifacts/multiasset-ppo/without-a500-v2'
    final_forward = forward / 'forward-complete-2026-v1'
    for src in sorted(final_forward.iterdir()):
        if src.is_file():
            copy(src, 'data/stock_forward/' + src.name, 'forward_data')
    for year in range(2019, 2027):
        annual = forward / f'forward-{year}-v1'
        for model, filename in [('LightGBM', 'model.txt'), ('XGBoost', 'model.ubj'), ('MLP', 'model.pt')]:
            for name in [filename, 'trained.json']:
                copy(annual / model / name, f'models/stock/{year}/{model}/{name}', 'stock_model')
        copy(annual / 'prepared.json', f'models/stock/{year}/prepared.json', 'model_metadata')

    bond = ROOT / 'artifacts/treasury-top10/research-v2'
    for src in sorted((bond / 'models').rglob('*')):
        if src.is_file():
            copy(src, 'models/bond/' + src.relative_to(bond / 'models').as_posix(), 'bond_model')
    for name in ['candidate-panel.parquet', 'model-scores.parquet']:
        copy(bond / name, 'data/bond/' + name, 'bond_input')
    hmm = ROOT / 'artifacts/joint-ppo/hmm-five-state-v1'
    copy(hmm / 'monthly_fits.json', 'models/hmm/monthly_fits.json', 'hmm_model')
    for name in ['five_states.csv', 'features.csv', 'mapping-evidence.json']:
        copy(hmm / name, 'data/hmm/' + name, 'hmm_input')
    cache = Path('D:/AI风险管理/q5-stock-bond-gold/research-d-v1')
    for name in ['states.parquet', 'schema.json']:
        copy(cache / 'inputs' / name, 'data/hmm/original_three_state/' + name, 'hmm_input')
    ppo = ROOT / 'artifacts/joint-ppo/treasury-reference-wide-resume-v1'
    for year in (2024, 2025, 2026):
        copy(ppo / f'policy-{year}/checkpoint-20.pt', f'models/ppo/{year}/checkpoint-20.pt', 'ppo_model')
        copy(ppo / f'policy-{year}/config.json', f'models/ppo/{year}/config.json', 'model_metadata')

    layout = dict(schema=1, model_scope='current_report_three_models',
        stock_model_years=list(range(2019, 2027)), ppo_model_years=[2024, 2025, 2026],
        hmm_preference_states=5, ppo_input_hmm_states=3,
        ppo_observation_dim=62, ppo_parameter_count=32903,
        raw_data='data/raw', stock_forward='data/stock_forward', models='models',
        path_map=[dict(source=e['source'], packaged=e['path']) for e in entries if e['kind']!='code'],
        requires_regeneration=['market-cache', 'training feature matrices'],
        replay_ready=False,
        note='精简源码与数据模型归档；原脚本路径未批量改写，重跑需按path_map适配并重建缓存。无历史账本、图表、报告或旧Git历史。')
    save(DEST / 'configs/package_layout.json', layout)
    (DEST / '.gitignore').write_text('data/\nmodels/\n__pycache__/\n*.pyc\n.venv/\n.venvs/\nartifacts/\n', encoding='utf-8')
    git = lambda *args: subprocess.check_output(['git', *args], cwd=DEST, stderr=subprocess.STDOUT).decode('utf-8', errors='replace').strip()
    git('init', '-b', 'delivery')
    git('config', 'user.name', 'Project Delivery')
    git('config', 'user.email', 'delivery@localhost')
    git('config', 'core.autocrlf', 'false')
    git('add', '-A')
    git('commit', '-m', 'Snapshot code for compact data and model delivery')
    assert not git('status', '--porcelain')
    git('fsck', '--full')
    # All receipts stay outside the requested code/data/model folder.
    save(OUT / 'source-manifest.json', entries)
    paths = sorted(p for p in DEST.rglob('*') if p.is_file())
    manifest = [dict(path=p.relative_to(DEST).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in paths]
    archive = OUT / '多资产风险管理_代码数据模型.zip'
    assert not archive.exists()
    last = time.monotonic()
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for i, p in enumerate(paths, 1):
            method = zipfile.ZIP_STORED if p.suffix in {'.zip', '.parquet'} or '.git/objects/' in p.as_posix() else zipfile.ZIP_DEFLATED
            z.write(p, DEST.name + '/' + p.relative_to(DEST).as_posix(), compress_type=method)
            if time.monotonic() - last > 15:
                print(json.dumps(dict(stage='compressing', files=i, total=len(paths))), flush=True)
                last = time.monotonic()
    with zipfile.ZipFile(archive) as z:
        for row in manifest:
            with z.open(DEST.name + '/' + row['path']) as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == row['sha256'], row['path']
    save(OUT / 'package-manifest.json', manifest)
    digest = sha(archive)
    archive.with_suffix('.zip.sha256').write_text(digest + '  ' + archive.name + '\n', encoding='utf-8')
    result = dict(status='complete', folder=str(DEST), archive=str(archive), files=len(paths),
                  folder_bytes=sum(e['bytes'] for e in manifest), zip_bytes=archive.stat().st_size,
                  sha256=digest, git_commit=git('rev-parse', 'HEAD'), git_fsck=True,
                  all_member_hashes_verified=True, replay_ready=False,
                  groups={k:sum(e['bytes'] for e in entries if e['kind']==k) for k in sorted({e['kind'] for e in entries})})
    save(OUT / 'complete.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
