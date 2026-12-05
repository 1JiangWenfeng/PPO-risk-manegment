"""Create an offline ZIP64 delivery: Git snapshot, original data and evidence."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib,json,os,shutil,subprocess,time,zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/releases/20261128'
STAGE=OUT/'stage/多资产风险管理_完整交付包'
GIT=shutil.which('git')
FINAL='多资产配置风险管理研究报告_v1.4.pdf'
TECH={'q5-stream-tech','q5-stock-bond-gold','q5-stock-bond-gold-engineering','multiasset-baselines-engineering'}
SKIP_PARTS={'.venvs','.venv','__pycache__','.pytest_cache','.pytest_tmp','.superpowers','.worktrees','.git'}


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def git(args,cwd):
    return subprocess.check_output([GIT,*args],cwd=cwd,stderr=subprocess.STDOUT).decode('utf-8',errors='replace').strip()


def status(stage,**values):
    row=dict(stage=stage,time=datetime.now().isoformat(),**values)
    save(OUT/'status.json',row);print(json.dumps(row,ensure_ascii=False),flush=True)


def main():
    assert not STAGE.exists(), 'Use a fresh export directory'
    OUT.mkdir(parents=True,exist_ok=True)
    STAGE.mkdir(parents=True)
    assert sha(ROOT/'artifacts/deliverables'/FINAL)=='79845393efda517a892238c3cf92e74233ac0efc39600c16070aa06fbeb7a544'
    mapping={};excluded=[]
    # Current working files, including uncommitted/untracked source changes.
    for name in ['src','scripts','tests','configs','docs']:
        for p in (ROOT/name).rglob('*'):
            if not p.is_file() or any(x in SKIP_PARTS for x in p.relative_to(ROOT).parts):continue
            if p.suffix in ('.pyc','.pyo','.otf','.ttf','.ttc') or p.name=='.env':continue
            dest=STAGE/'github-project'/p.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    for name in ['.gitignore','AGENTS.md','README.md','pyproject.toml']:
        shutil.copy2(ROOT/name,STAGE/'github-project'/name)
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ('.toml','.yaml','.yml','.txt') and p.name!='pyproject.toml':
            shutil.copy2(p,STAGE/'github-project'/p.name)
    # Package data is included in ZIP, but is not added to the Git object store.
    for p in (ROOT.parent/'数据').rglob('*'):
        if p.is_file():mapping['数据/'+p.relative_to(ROOT.parent/'数据').as_posix()]=p
    for p in (ROOT/'artifacts').rglob('*'):
        if not p.is_file():continue
        r=p.relative_to(ROOT/'artifacts');parts=r.parts
        if parts[0] in {'releases','package-maintenance'} or any(x in SKIP_PARTS for x in parts):continue
        reason=None
        if parts[0] in TECH and p.suffix.lower() not in ('.json','.md','.txt','.log','.csv','.py','.yaml','.yml'):
            reason='旧技术准备缓存；保留源码、清单和失败记录，原实体未删除'
        elif parts[0].startswith('report-') and p.suffix.lower() in ('.png','.pdf','.aux','.log','.out','.toc'):
            reason='报告渲染中间件；最终PDF、源码及图素材另行保留'
        elif p.suffix.lower() in ('.pyc','.pyo','.pid'):
            reason='可重建字节码或过期进程标识'
        if reason:
            excluded.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,reason=reason));continue
        mapping['github-project/artifacts/'+r.as_posix()]=p
    # Minimal exact production inputs needed by the final three-model pipeline.
    cache=Path('D:/AI风险管理/q5-stock-bond-gold/research-d-v1')
    names=['manifest.json','inputs/schema.json','inputs/states.parquet','market-cache/prices.npy',
           'market-cache/prepared/returns.npy',*[f'market-cache/raw/{k}.npy' for k in ('close','high','low','volume','amt','pct_chg')]]
    for name in names:
        p=cache/name;assert p.is_file();mapping['runtime-cache/research-d-v1/'+name]=p
    history=STAGE/'history';history.mkdir()
    git(['bundle','create',str(history/'project-history.bundle'),'--all'],ROOT)
    git(['bundle','verify',str(history/'project-history.bundle')],ROOT)
    (history/'working-tree-status.txt').write_text(git(['status','--short'],ROOT)+'\n',encoding='utf-8')
    save(history/'provenance.json',dict(source_head=git(['rev-parse','HEAD'],ROOT),
        source_branch=git(['branch','--show-current'],ROOT),current_worktree_captured=True,
        note='原Git提交历史在bundle；当前未提交代码亦进入独立快照仓库，不更改原仓库提交。'))
    save(STAGE/'EXCLUSIONS.json',excluded)
    (STAGE/'README_交付说明.md').write_text('''# 多资产风险管理完整交付包

## 文件入口

- 最终报告：`github-project/artifacts/deliverables/多资产配置风险管理研究报告_v1.4.pdf`，21页、30个编号公式。
- LaTeX正文与图素材：`github-project/docs/reports/multiasset-risk-balanced-v13/`；同目录关联的Fandol字体需由本机TeX环境提供，字体二进制与虚拟环境不随包分发。
- 最新一亿元对照：`github-project/docs/三模型一亿元回测结果.md`及`github-project/artifacts/joint-ppo/capital-100m-v3/`。
- 原始数据：`数据/`，含A股Parquet、国债ZIP、黄金ZIP、ETF数据和来源说明。
- 所需历史行情缓存：`runtime-cache/research-d-v1/`。这里提供报告模型实际读取的子集；原完整缓存清单保留，仅对所需文件核验，不宣称所有历史缓存均已随包复制。
- 代码、配置、模型、年度预测、回测账本及失败记录位于`github-project/`。
- 原报告各版本导出在`github-project/artifacts/archives/report-history-20261128.zip`，外层仅展示最终报告。

## Git使用

`github-project/.git`是当前代码与文档的独立快照仓库，默认无远程地址。原项目已提交历史另存`history/project-history.bundle`。最新未提交源码也已纳入快照；原仓库不被重置或提交。

```powershell
cd github-project
git status
git log -1
```

数据、模型、回测账本和PDF包含在本ZIP中，但由`.gitignore`排除，不塞进Git对象库。

## 环境与核验

需要Python 3.11以上，依赖声明见`pyproject.toml`，本机实际环境版本另见`environment-packages.txt`。该清单用于环境参考，不复制虚拟环境。先解压完整ZIP，保持三个顶层目录相对位置，然后：

```powershell
python verify_package.py
cd github-project
python scripts/portable_report.py --verify
# 可用内存至少5 GiB时核验真实输入和年度PPO检查点：
python scripts/portable_report.py --smoke
# 如需新的六账户资金尺度回放，必须使用新的输出目录：
python scripts/portable_report.py --output artifacts/joint-ppo/my-capital-replay
```

`portable_report.py`仅在本进程将历史D盘缓存位置改为包内相对路径，不修改冻结生产源码。旧研究脚本保留原始路径用于追溯，迁移运行前按各协议调整。模型训练所需、此前已清理的特征矩阵必须由原数据按相应协议重建；本包不将缺失缓存伪装为完整训练环境。

## 研究口径

最终PDF仍使用原报告冻结结果，一亿元实验单独保存。模型为满仓股票、五状态HMM-CVaR和三状态输入加宽PPO-CVaR；不是五状态输入PPO。历史评价为非盲研究，连续数量、每边5bp，未新增市场冲击模型。数据来源及研究假设见项目说明，不把本包视为可直接实盘的系统。

`MANIFEST.json`给出ZIP各文件SHA256；`EXCLUSIONS.json`列出未打包的旧技术缓存。原始资料和金融证据未因打包删除。
''',encoding='utf-8')
    (STAGE/'verify_package.py').write_text('''from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
m=json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
for i,e in enumerate(m['files'],1):
 p=root/e['path']
 assert p.resolve().is_relative_to(root), e['path']
 assert p.stat().st_size==e['bytes'], e['path']
 with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==e['sha256'],e['path']
 if i%1000==0: print(i,'files verified',flush=True)
print('PASS',len(m['files']),'files')
''',encoding='utf-8')
    # Record installed dependency versions without exporting credentials or local pip URLs.
    py=ROOT/'.venvs/q5-replay/Scripts/python.exe'
    env=subprocess.check_output([str(py),'-c',"import importlib.metadata as m; print('\\n'.join(sorted({d.metadata['Name']+'=='+d.version for d in m.distributions() if d.metadata['Name']})))"]).decode('utf-8')
    (STAGE/'environment-packages.txt').write_text(env,encoding='utf-8')
    repo=STAGE/'github-project'
    git(['init','-b','delivery'],repo)
    git(['config','user.name','Project Delivery'],repo)
    git(['config','user.email','delivery@localhost'],repo)
    git(['config','core.autocrlf','false'],repo)
    git(['add','-A'],repo)
    git(['commit','-m','Archive final report v1.4 and current research source'],repo)
    assert git(['status','--porcelain'],repo)==''
    fsck=git(['fsck','--full'],repo)
    save(STAGE/'GIT_SNAPSHOT.json',dict(commit=git(['rev-parse','HEAD'],repo),branch='delivery',fsck=fsck,clean=True,remote=None))
    for p in STAGE.rglob('*'):
        if p.is_file():mapping[p.relative_to(STAGE).as_posix()]=p
    assert not any('\\' in k or k.startswith('/') or '..' in Path(k).parts for k in mapping)
    inventory=[dict(path=n,source=str(p),bytes=p.stat().st_size) for n,p in sorted(mapping.items())]
    save(OUT/'inventory.json',inventory)
    size=sum(e['bytes'] for e in inventory)
    status('inventory_ready',files=len(inventory),uncompressed_gib=size/2**30,excluded_gib=sum(e['bytes'] for e in excluded)/2**30)
    archive=OUT/'多资产风险管理_完整Git项目包_20261128.zip'
    assert not archive.exists()
    records=[];done=0;last=time.monotonic()
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for e in inventory:
            p=Path(e['source']);st=p.stat();h=hashlib.sha256()
            info=zipfile.ZipInfo.from_file(p,arcname=STAGE.name+'/'+e['path'])
            info.compress_type=zipfile.ZIP_STORED if p.suffix.lower() in ('.zip','.pdf','.png','.jpg','.parquet','.xlsx','.docx') or '.git/objects/' in e['path'] else zipfile.ZIP_DEFLATED
            info._compresslevel=3
            with p.open('rb') as source,z.open(info,'w',force_zip64=True) as dest:
                while chunk:=source.read(4*1024*1024):
                    dest.write(chunk);h.update(chunk);done+=len(chunk)
            assert (st.st_size,st.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns),str(p)
            records.append(dict(path=e['path'],bytes=st.st_size,sha256=h.hexdigest()))
            if time.monotonic()-last>=12:
                status('compressing',files=len(records),total_files=len(inventory),read_gib=done/2**30,total_gib=size/2**30);last=time.monotonic()
        manifest=dict(schema=1,created=datetime.now().isoformat(),files=records,
            final_report_sha256='79845393efda517a892238c3cf92e74233ac0efc39600c16070aa06fbeb7a544')
        z.writestr(STAGE.name+'/MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    save(OUT/'package-manifest.json',manifest)
    status('verify_zip',zip_gib=archive.stat().st_size/2**30)
    with zipfile.ZipFile(archive) as z:
        for i,e in enumerate(records,1):
            with z.open(STAGE.name+'/'+e['path']) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==e['sha256'],e['path']
            if time.monotonic()-last>=15:
                status('verify_zip',verified=i,total=len(records));last=time.monotonic()
    checksum=sha(archive)
    archive.with_suffix('.zip.sha256').write_text(checksum+'  '+archive.name+'\n',encoding='utf-8')
    status('complete',archive=str(archive),sha256=checksum,files=len(records),zip_bytes=archive.stat().st_size,uncompressed_bytes=size)
    save(OUT/'complete.json',dict(archive=str(archive),sha256=checksum,files=len(records),zip_bytes=archive.stat().st_size,uncompressed_bytes=size,git_fsck=True,all_member_hashes_verified=True,stage=str(STAGE)))


if __name__=='__main__':main()
