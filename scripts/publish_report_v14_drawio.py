"""Verify the figure-only revision, then publish the workspace report."""
from hashlib import sha256
import json
import re
import shutil
from xml.etree import ElementTree as ET
import zipfile

from PIL import ImageChops
import pypdfium2 as pdfium

from update_report_v14_drawio import ROOT, SOURCE, DEST, EVIDENCE


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def validate(before, after):
    picture_pattern = r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}'
    for source in SOURCE.glob('*.tex'):
        if source.name == 'headers.tex':
            continue
        original = source.read_text(encoding='utf-8')
        updated = (DEST / source.name).read_text(encoding='utf-8')
        if source.name in ('methods.tex', 'experiment.tex'):
            original = re.sub(picture_pattern, '', original, count=1, flags=re.S)
            updated = re.sub(r'\\includegraphics\[width=\.96\\textwidth\]\{figures/(architecture|timeline)\.pdf\}', '', updated, count=1)
        assert original == updated, source.name
    for source in (SOURCE/'figures').iterdir():
        if source.stem != 'network':
            assert digest(source) == digest(DEST/'figures'/source.name), source.name
    for name in ('architecture', 'network', 'timeline'):
        graph = ET.parse(DEST/'figures'/f'{name}.drawio')
        cells = graph.findall('.//mxCell')
        ids = {cell.attrib['id'] for cell in cells}
        assert len(ids) == len(cells)
        assert all(cell.get('source') in ids and cell.get('target') in ids for cell in cells if cell.get('edge') == '1')
    log = (EVIDENCE/'main.log').read_text(encoding='utf-8')
    assert not re.search(r'Overfull|Missing character|undefined|multiply defined', log, flags=re.I)
    changed = []
    with pdfium.PdfDocument(before) as base, pdfium.PdfDocument(after) as result:
        assert len(base) == len(result) == 22
        for i in range(len(result)):
            a = base[i].render(scale=1.25).to_pil().convert('RGB')
            b = result[i].render(scale=1.25).to_pil().convert('RGB')
            if ImageChops.difference(a, b).getbbox():
                changed.append(i+1)
                b.save(EVIDENCE/f'page-{i+1}.png')
    assert changed == [5, 8, 11], changed
    return changed


def publish():
    deliverables = ROOT/'artifacts/deliverables'
    name = '多资产配置风险管理研究报告_v1.4'
    report = deliverables/f'{name}.pdf'
    registry = ROOT/'configs/report-current-evidence.json'
    binding = json.loads(registry.read_text(encoding='utf-8'))
    assert digest(report) == binding['pdf_sha256']
    changed = validate(report, EVIDENCE/'main.pdf')

    for suffix in ('.pdf', '.manifest.json', '_LaTeX源文件.zip'):
        old_path = deliverables/(name+suffix)
        shutil.copy2(old_path, EVIDENCE/(name+suffix))
    binding.update(revision='用 drawio 技能优化三幅流程和结构图',
                   source=DEST.relative_to(ROOT).as_posix(), evidence=EVIDENCE.relative_to(ROOT).as_posix(),
                   previous_pdf_sha256=binding['pdf_sha256'], pdf_sha256=digest(EVIDENCE/'main.pdf'),
                   diagrams_unchanged=False, diagram_pages=changed, diagram_skill='drawio',
                   diagram_format='native draw.io XML', diagram_pdf_renderer='ReportLab')
    with zipfile.ZipFile(deliverables/f'{name}_LaTeX源文件.zip','w',zipfile.ZIP_DEFLATED) as bundle:
        for path in DEST.rglob('*'):
            if path.is_file():
                bundle.write(path,path.relative_to(DEST.parent).as_posix())
        for path in (DEST.parent/'multiasset-risk-team-v13/fonts').glob('*.otf'):
            bundle.write(path,path.relative_to(DEST.parent).as_posix())
        bundle.writestr('编译说明.txt','在 multiasset-risk-v14-drawio 目录运行 XeLaTeX main.tex。保留同级字体目录。figures 目录含三幅可编辑 .drawio 源图。')
    shutil.copy2(EVIDENCE/'main.pdf',report)
    save(registry,binding)
    save(deliverables/f'{name}.manifest.json',binding)
    save(EVIDENCE/'final-check.json',dict(changed_pages=changed, unchanged_page_count=19,
         pages=22, pdf_sha256=binding['pdf_sha256'], other_figures_identical=True, desktop_copy_pending=True))
    entry=('2026-11-28：用 drawio 技能重绘 v1.4 的多资产配置流程、PPO-CVaR 结构和交易时序三图。'
           '保留可编辑 `.drawio` 文件，并将对应矢量 PDF 嵌入第 5、8、11 页。'
           '源文件及图形见 `docs/reports/multiasset-risk-v14-drawio/`，其余 19 页渲染一致。'
           '当前报告入口为 `configs/report-current-evidence.json`。')
    for name in ('AGENTS.md','docs/项目说明.md','docs/版本迭代记录.md'):
        path=ROOT/name
        heading,rest=path.read_text(encoding='utf-8').split('\n',1)
        path.write_text(f'{heading}\n\n{entry}\n{rest}',encoding='utf-8')
    print('Verified and published. Updated pages:',changed)


if __name__ == '__main__':
    publish()
