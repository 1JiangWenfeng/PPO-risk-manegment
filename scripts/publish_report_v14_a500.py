from pathlib import Path
import json,re,shutil,zipfile
from report_joint_bond_selection import read,digest
import update_report_v14_a500 as revision

ROOT=Path(__file__).resolve().parents[1]
OUT=revision.OUT;SRC=revision.DST;DEL=ROOT/'artifacts/deliverables';NAME='多资产配置风险管理研究报告_v1.4'
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
revision.audit_source()
check=read(OUT/'pdf-check.json');assert check['pages']==22 and check['metrics_checked'] and not check['bounds_issues']
assert not re.search('Overfull|Missing character|undefined|multiply defined',(OUT/'main.log').read_text(encoding='utf-8'))
assert digest(DEL/(NAME+'.pdf'))==read(OUT/'sources.json')['previous_report_sha256']
shutil.copy2(OUT/'main.pdf',DEL/(NAME+'.pdf'))
binding=read(ROOT/'configs/report-current-evidence.json')
binding.update(revision='加入A500独立基准并统一优化六幅实证图片',source=SRC.relative_to(ROOT).as_posix(),
    evidence=OUT.relative_to(ROOT).as_posix(),pdf_sha256=digest(OUT/'main.pdf'),
    previous_pdf_sha256=read(OUT/'sources.json')['previous_report_sha256'],a500_comparison='artifacts/joint-ppo/a500-five-methods-v1',
    a500_cost=0,a500_normalization='close / close_20231229',other_cost_per_side=.001,
    skills_used=['scientific-visualization','matplotlib'],all_equations_unchanged=True,diagrams_unchanged=True,
    unchanged_tex_files=['methods.tex','theory.tex','references.tex','table-weights.tex','table-risk.tex'],
    new_training_this_edit=False,new_backtest_this_edit=False,pages=22,numbered_equations=30,figures=9,tables=12)
save(ROOT/'configs/report-current-evidence.json',binding);save(DEL/(NAME+'.manifest.json'),binding)
with zipfile.ZipFile(DEL/(NAME+'_LaTeX源文件.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    for p in SRC.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(SRC.parent).as_posix())
    for p in (SRC.parent/'multiasset-risk-team-v13/fonts').glob('*.otf'):z.write(p,p.relative_to(SRC.parent).as_posix())
    z.writestr('编译说明.txt','在 multiasset-risk-v14-a500 目录运行 XeLaTeX main.tex；保留同级字体目录。A500不扣费，其余四组每边10bp。本次未重训或回测。')
entry='2026-11-28：用户要求将A500基准正式写入v1.4，并调用scientific-visualization、matplotlib美化图片。已同名更新摘要、比较设置、全期/分年/相对指标和结论；四组策略每边10bp，A500为不扣费价格指数，以2023-12-29收盘归一，并注明首日收盘买入扣费的敏感性口径。六幅实证图统一五组配色、线型和字体；持仓图保留四组，风险预算图保留三模型，不虚构指数约束。22页、9图12表30式；全部公式、模型方法、理论、参考文献、结构图和流程图保持。PDF指标、页面边界和编译日志检查通过。来源artifacts/joint-ppo/a500-five-methods-v1；当前报告绑定configs/report-current-evidence.json，源文件docs/reports/multiasset-risk-v14-a500。本次无新训练或回测。'
for name in ['AGENTS.md','docs/项目说明.md','docs/版本迭代记录.md']:
    p=ROOT/name;s=p.read_text(encoding='utf-8');assert entry not in s;first,rest=s.split('\n',1)
    p.write_text(first+'\n\n'+entry+'\n'+rest,encoding='utf-8')
p=ROOT/'README.md';s=p.read_text(encoding='utf-8');a=s.index('当前报告采用');b=s.index('\n\n',a)
s=s[:a]+'当前报告采用**28因子选债、每边10bp的满仓股票、五状态HMM-CVaR与加宽PPO-CVaR**，比较四类等权及A500独立指数基准。A500/等权/满仓股票/HMM/PPO夏普为0.6102/1.2994/1.0287/1.4208/1.9176；A500指数不扣费，四组策略每边10bp。评价666日，已查看历史区间。报告22页，六幅实证图已统一样式，方法与30个公式保持。[当前报告v1.4](artifacts/deliverables/多资产配置风险管理研究报告_v1.4.pdf) · [当前报告证据](configs/report-current-evidence.json) · [A500比较](docs/A500与四组10bp策略样本外对比.md)。'+s[b:];p.write_text(s,encoding='utf-8')
(ROOT/'docs/报告A500基准与图片修订记录.md').write_text('# 报告A500基准与图片修订记录\n\n'+entry+'\n\n修改前PDF、manifest和LaTeX包保存于`artifacts/report-v14-a500/`；正文diff、图形来源、PDF文字与逐页检查亦在该目录。报告v1.4同名覆盖，不影响原模型、行情或回测结果。\n',encoding='utf-8')
save(OUT/'final-check.json',dict(**binding,source_zip_sha256=digest(DEL/(NAME+'_LaTeX源文件.zip')),desktop_copy_pending=True))
print('Published workspace PDF:',binding['pdf_sha256'])
