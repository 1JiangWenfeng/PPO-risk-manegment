"""Publish the audited report inside the workspace; desktop copy is separate."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile,difflib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/report-v14-tenbp-benchmark'
SRC=ROOT/'docs/reports/multiasset-risk-v14-tenbp-benchmark'
OLD=ROOT/'docs/reports/multiasset-risk-v14-word-revision'
DEL=ROOT/'artifacts/deliverables'
NAME='多资产配置风险管理研究报告_v1.4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
check=read(OUT/'pdf-check.json');assert check['pages']==22 and check['metrics_checked'] and not check['bounds_issues']
assert not re.search('Overfull|Missing character|undefined|multiply defined',(OUT/'main.log').read_text(encoding='utf-8'))
pat=re.compile(r'\\begin\{equation\}.*?\\end\{equation\}',re.S)
count=0;diff=[];unchanged=[]
for p in OLD.glob('*.tex'):
    old=p.read_text(encoding='utf-8');new=(SRC/p.name).read_text(encoding='utf-8')
    assert pat.findall(old)==pat.findall(new),p.name
    count+=len(pat.findall(new))
    diff.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='Word修订/'+p.name,tofile='28因子10bp/'+p.name))
    if old==new:unchanged.append(p.name)
assert count==30
assert 'theory.tex' in unchanged and 'references.tex' in unchanged
assert sha(OLD/'figures/network.pdf')==sha(SRC/'figures/network.pdf')
(OUT/'source-changes.diff').write_text(''.join(diff),encoding='utf-8')
shutil.copy2(OUT/'main.pdf',DEL/(NAME+'.pdf'))
manifest=dict(report_version='1.4',revision='28个数值因子、每边10bp与四类等权基准同步',
 pages=22,numbered_equations=30,figures=9,tables=12,pdf_sha256=sha(OUT/'main.pdf'),
 source=SRC.relative_to(ROOT).as_posix(),evidence=OUT.relative_to(ROOT).as_posix(),
 model_run='artifacts/joint-ppo/ten-bp-v4',benchmark_run='artifacts/joint-ppo/equal25-a500-all-bonds-v1',
 numeric_treasury_factors=28,explicit_missing_masks=False,cost_per_side=.001,
 ppo_retrained_at_cost_per_side=.001,ppo_state_count=3,hmm_preference_state_count=5,
 ppo_parameters=32903,new_training_this_edit=False,new_backtest_this_edit=False,
 previous_pdf_sha256='3681c268419e1e832981096b29feb14b3cac5e6b76fb3cdd2682b95464f918c4',
 unchanged_tex_files=unchanged,all_equations_unchanged=True)
save(DEL/(NAME+'.manifest.json'),manifest)
binding=dict(**manifest,report_pdf=(DEL/(NAME+'.pdf')).relative_to(ROOT).as_posix(),
 account_paths=read(OUT/'report-evidence.json')['account_paths'],
 historic_model_registry='configs/course-report-models.json',
 historic_registry_role='保留历史五状态HMM路径供既有训练脚本加载；当前报告指标以本文件及新运行清单为准。')
save(ROOT/'configs/report-current-evidence.json',binding)
with zipfile.ZipFile(DEL/(NAME+'_LaTeX源文件.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for p in SRC.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(SRC.parent).as_posix())
    for p in (SRC.parent/'multiasset-risk-team-v13/fonts').glob('*.otf'):
        z.write(p,p.relative_to(SRC.parent).as_posix())
    z.writestr('编译说明.txt','在 multiasset-risk-v14-tenbp-benchmark 目录运行 XeLaTeX main.tex；保留同级字体目录。数值与图形来自已完成回测，本次未训练或回测。')
entry='2026-11-28：按用户要求同名更新v1.4报告，采用28个数值因子、无额外缺失标记的选债模型及每边10bp三模型，并加入A500＋全部合格国债等权＋Au99.99＋现金各25%基准。三模型取自ten-bp-v4，PPO在10bp环境完成年度重训；基准取自equal25-a500-all-bonds-v1。满仓股票/HMM/PPO/等权基准夏普分别1.0287/1.4208/1.9176/1.2994，日CVaR95分别4.9791%/2.2191%/1.4015%/1.2878%。PPO全期夏普最高，等权基准尾部损失与回撤最低。报告22页、9图12表30式，全部公式及理论、参考文献保持；仅更新受影响方法、结果及相关图表。当前报告绑定configs/report-current-evidence.json；旧course-report-models.json继续保留历史HMM加载用途，不作为新报告指标入口。本次无新训练或回测。'
for name in ['AGENTS.md','docs/项目说明.md','docs/版本迭代记录.md']:
    p=ROOT/name;s=p.read_text(encoding='utf-8');first,rest=s.split('\n',1)
    assert entry not in s
    p.write_text(first+'\n\n'+entry+'\n'+rest,encoding='utf-8')
p=ROOT/'README.md';s=p.read_text(encoding='utf-8');a=s.index('当前最终报告采用');b=s.index('\n\n',a)
s=s[:a]+'当前报告采用**28因子选债、每边10bp的满仓股票、五状态HMM-CVaR与加宽PPO-CVaR**，加入四类各25%等权基准。四组夏普依次为1.0287、1.4208、1.9176、1.2994；PPO全期夏普最高，等权基准尾部风险和回撤最低。评价为2024年1月至2026年9月，共666日，历史区间已查看。[当前报告v1.4](artifacts/deliverables/多资产配置风险管理研究报告_v1.4.pdf) · [当前报告证据绑定](configs/report-current-evidence.json) · [更新记录](docs/报告28因子10bp与等权基准同步记录.md)。'+s[b:];p.write_text(s,encoding='utf-8')
p=ROOT/'configs/current-treasury-model.json';v=read(p);v.update(report_changed=True,current_report_evidence='configs/report-current-evidence.json');save(p,v)
(ROOT/'docs/报告28因子10bp与等权基准同步记录.md').write_text('# 报告28因子、10bp与等权基准同步记录\n\n'+entry+'\n\n- 来源：`artifacts/joint-ppo/ten-bp-v4`（156份清单文件）与`equal25-a500-all-bonds-v1`（11份清单文件），逐文件哈希通过；四组666日净收益和六项全期指标重算一致。\n- 选债：28数值列、训练期中位数填补、无额外掩码；筛选得分前20%，新券等权、旧券只减不加。\n- 基准：周度25%目标，不等同每日固定25%；国债是本地沪深合格发行期次，非全国所有存续国债。A500为价格指数代理，发布前含回溯数据，仅用于基准比较。\n- 六幅实证图重绘，网络图与流程图保持；三模型情景CVaR图未虚构基准风险预算。\n- 保留同名v1.4；更新前PDF、manifest和源文件包在`artifacts/report-v14-tenbp-benchmark/`。\n- PDF文字/数值/边界、22页视觉检查、TeX警告核验通过；diff、来源、绘图说明均保留。\n',encoding='utf-8')
save(OUT/'final-check.json',dict(**manifest,source_zip_sha256=sha(DEL/(NAME+'_LaTeX源文件.zip')),desktop_copy_pending=True))
print(json.dumps(manifest,ensure_ascii=False,indent=2))
