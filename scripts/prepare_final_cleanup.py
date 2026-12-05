"""Archive superseded report exports before an explicit PowerShell deletion pass."""
from pathlib import Path
import hashlib,json,zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'artifacts/archives/report-history-20261128.zip'
PLAN=ROOT/'artifacts/package-maintenance/20261128'
FINAL=ROOT/'artifacts/deliverables/多资产配置风险管理研究报告_v1.4.pdf'
SHA='79845393efda517a892238c3cf92e74233ac0efc39600c16070aa06fbeb7a544'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    assert sha(FINAL)==SHA
    assert not DEST.exists(), 'Do not overwrite an archive'
    PLAN.mkdir(parents=True,exist_ok=True);DEST.parent.mkdir(exist_ok=True)
    files=[p for p in (ROOT/'artifacts/deliverables').iterdir() if p.is_file() and p!=FINAL]
    # Historical rendering scratch, not model training/backtest logs or evidence.
    for folder in (ROOT/'artifacts').glob('report-*'):
        if not folder.is_dir() or folder.name=='report-balanced-v13':continue
        for p in folder.iterdir():
            if p.is_file() and (p.name.startswith(('page-','contact-')) or p.suffix in ('.aux','.log','.toc','.out') or p.name=='main.pdf'):
                files.append(p)
    entries=[]
    with zipfile.ZipFile(DEST,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in sorted(set(files)):
            assert p.resolve().is_relative_to(ROOT/'artifacts') and p.is_file()
            row=dict(path=str(p.resolve()),relative=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            entries.append(row);z.write(p,row['relative'])
        z.writestr('archive-manifest.json',json.dumps(entries,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(DEST) as z:
        for e in entries:
            with z.open(e['relative']) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==e['sha256']
    plan=dict(final_report=str(FINAL),final_sha256=SHA,archive=str(DEST),archive_sha256=sha(DEST),
        archive_verified=True,files=entries,total_bytes=sum(e['bytes'] for e in entries))
    (PLAN/'cleanup-plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in plan.items() if k!='files'},ensure_ascii=False),flush=True)


if __name__=='__main__':run()
