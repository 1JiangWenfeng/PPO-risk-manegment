"""Render the Chinese discussion handbook without running any research code.

Requires ReportLab. Source text is authoritative; PDFs are ignored build outputs.
Run with --help for portable font/output options.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, KeepTogether, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
TITLE = '项目模型方法架构与实施讨论手册'
NAVY = colors.HexColor('#17364A')
TEAL = colors.HexColor('#087F83')
INK = colors.HexColor('#263846')
MUTED = colors.HexColor('#647887')
PALE = colors.HexColor('#EEF5F7')
LINE = colors.HexColor('#D8E4E9')
WIDTH, HEIGHT = A4
MARGIN = 48
CONTENT = WIDTH - MARGIN * 2


def rich(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    return text


class Ribbon(Flowable):
    def __init__(self, label: str):
        Flowable.__init__(self)
        self.label = label
        self.width, self.height = CONTENT, 27

    def draw(self):
        self.canv.setFillColor(TEAL)
        self.canv.roundRect(0, 3, 175, 22, 4, fill=1, stroke=0)
        self.canv.setFillColor(colors.white)
        self.canv.setFont('YaHeiBold', 9)
        self.canv.drawString(10, 10, self.label)


class Handbook(BaseDocTemplate):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, pagesize=A4, leftMargin=MARGIN,
                         rightMargin=MARGIN, topMargin=60, bottomMargin=51,
                         title=TITLE, author='项目研究小组',
                         subject='ETF、A股、Q5与多资产PPO的方法架构及实施讨论',
                         **kwargs)
        self.chapter = '研究方法 / 团队讨论'
        self.headings = []
        frame = Frame(MARGIN, 51, CONTENT, HEIGHT - 111,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates(PageTemplate(id='body', frames=frame,
                                          onPage=self.page_header,
                                          onPageEnd=self.page_footer))

    def page_header(self, canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, HEIGHT - 9, WIDTH, 9, fill=1, stroke=0)
        if doc.page > 1:
            canvas.setFillColor(MUTED)
            canvas.setFont('YaHei', 8)
            canvas.drawString(MARGIN, HEIGHT - 34, '资产配置风险管理 · 方法与实施讨论')
            canvas.drawRightString(WIDTH - MARGIN, HEIGHT - 34, '2026.11.21  /  研究快照')
            canvas.setStrokeColor(LINE)
            canvas.line(MARGIN, HEIGHT - 43, WIDTH - MARGIN, HEIGHT - 43)
        canvas.restoreState()

    def page_footer(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(LINE)
        canvas.line(MARGIN, 39, WIDTH - MARGIN, 39)
        canvas.setFillColor(MUTED)
        canvas.setFont('YaHei', 8)
        canvas.drawString(MARGIN, 25, '本地研究 · 数据未认证 · 无正式晋升模型')
        canvas.setFont('YaHeiBold', 9)
        canvas.drawRightString(WIDTH - MARGIN, 25, f'{doc.page:02d}')
        canvas.restoreState()

    def afterFlowable(self, item):
        if isinstance(item, Paragraph) and item.style.name in ('Section', 'CoverTitle'):
            title = item.getPlainText()
            key = f'section-{len(self.headings)}'
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, 0, False)
            self.headings.append({'title': title, 'page': self.page})


def styles():
    base = dict(fontName='YaHei', textColor=INK, wordWrap='CJK',
                alignment=TA_LEFT, splitLongWords=True)
    body = ParagraphStyle('Body', fontSize=10.5, leading=18,
                          spaceAfter=11, **base)
    return {
        'body': body,
        'h1': ParagraphStyle('CoverTitle', parent=body, fontName='YaHeiBold',
                             fontSize=27, leading=39, textColor=NAVY,
                             spaceBefore=16, spaceAfter=22),
        'h2': ParagraphStyle('Section', parent=body, fontName='YaHeiBold',
                             fontSize=18, leading=27, textColor=NAVY,
                             spaceAfter=18, keepWithNext=True),
        'cell': ParagraphStyle('Cell', parent=body, fontSize=9.0, leading=14,
                               spaceAfter=0),
        'th': ParagraphStyle('TH', parent=body, fontName='YaHeiBold',
                             fontSize=9.0, leading=14, spaceAfter=0,
                             textColor=colors.white),
        'diagram': ParagraphStyle('Diagram', parent=body, fontSize=10,
                                  leading=16, spaceAfter=0),
        'bullet': ParagraphStyle('Bullet', parent=body, leftIndent=12,
                                 firstLineIndent=-9, spaceAfter=7),
    }


def make_table(rows, st):
    n = len(rows[0])
    if n == 3:
        fractions = [.25, .34, .41]
    elif n == 4:
        fractions = [.17, .29, .37, .17]
        if rows[0][0] == '执行年份':
            fractions = [.19, .31, .25, .25]
        elif rows[0][0] == '项目':
            fractions = [.19, .27, .27, .27]
        elif rows[0][0] == '观察项':
            fractions = [.26, .20, .20, .34]
    elif n == 6:
        fractions = [.10, .25, .17, .14, .17, .17]
    elif n == 2:
        fractions = [.28, .72]
    else:
        fractions = [1/n] * n
    data = [[Paragraph(rich(c), st['th' if i == 0 else 'cell'])
             for c in row] for i, row in enumerate(rows)]
    tab = Table(data, colWidths=[CONTENT * f for f in fractions],
                repeatRows=1, hAlign='LEFT')
    tab.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [PALE, colors.white]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 7),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, 0), (-1, 0), .5, TEAL),
        ('LINEBELOW', (0, 1), (-1, -1), .3, LINE),
    ]))
    return [tab, Spacer(1, 13)]


def make_diagram(lines, st):
    rows = []
    for i, line in enumerate(lines, 1):
        number = Paragraph(f'<font color="white">{i:02d}</font>', st['diagram'])
        rows.append([number, Paragraph(rich(line), st['diagram'])])
    tab = Table(rows, colWidths=[35, CONTENT - 35], hAlign='LEFT')
    tab.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), TEAL),
        ('BACKGROUND', (1, 0), (1, -1), PALE),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 9),
        ('RIGHTPADDING', (0, 0), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LINEBELOW', (0, 0), (-1, -2), 2, colors.white),
    ]))
    return KeepTogether([tab, Spacer(1, 17)])


def parse_md(source, st):
    flow = [Ribbon('研究架构 / IMPLEMENTATION GUIDE')]
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
        elif line == '<!-- pagebreak -->':
            flow.append(PageBreak())
            i += 1
        elif line.startswith(':::diagram'):
            i += 1
            values = []
            while lines[i].strip() != ':::':
                values.append(lines[i].strip())
                i += 1
            flow.append(make_diagram(values, st))
            i += 1
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [x.strip() for x in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', x) for x in cells):
                    rows.append(cells)
                i += 1
            if not all(len(r) == len(rows[0]) for r in rows):
                raise ValueError('Table column mismatch')
            flow.extend(make_table(rows, st))
        elif line.startswith('## '):
            flow.append(Paragraph(rich(line[3:]), st['h2']))
            i += 1
        elif line.startswith('# '):
            flow.append(Paragraph(rich(line[2:]), st['h1']))
            i += 1
        elif line.startswith('- '):
            flow.append(Paragraph('• ' + rich(line[2:]), st['bullet']))
            i += 1
        else:
            para = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '|', ':::', '<!--', '- ')):
                para.append(lines[i].strip())
                i += 1
            flow.append(Paragraph(rich(' '.join(para)), st['body']))
    return flow


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=ROOT / 'docs' / (TITLE + '.md'))
    ap.add_argument('--output', type=Path, default=ROOT / 'artifacts/deliverables' / (TITLE + '.pdf'))
    ap.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    ap.add_argument('--bold-font', type=Path, default=Path('C:/Windows/Fonts/msyhbd.ttc'))
    ap.add_argument('--build-record', type=Path, default=ROOT / 'artifacts/documentation/20261121-model-architecture/build.json')
    args = ap.parse_args()
    for name, path in [('YaHei', args.font), ('YaHeiBold', args.bold_font)]:
        pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=0))
    pdfmetrics.registerFontFamily('YaHei', normal='YaHei', bold='YaHeiBold',
                                  italic='YaHei', boldItalic='YaHeiBold')
    raw = args.source.read_bytes()
    source = raw.decode('utf-8-sig')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = Handbook(str(args.output), pageCompression=1, invariant=1)
    doc.build(parse_md(source, styles()))
    expected = source.count('<!-- pagebreak -->') + 1
    record = {
        'source': str(args.source), 'source_sha256': hashlib.sha256(raw).hexdigest(),
        'output': str(args.output), 'pdf_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'pages': doc.page, 'expected_pages': expected, 'headings': doc.headings,
        'research_executed': False,
    }
    args.build_record.parent.mkdir(parents=True, exist_ok=True)
    args.build_record.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    if doc.page != expected:
        raise RuntimeError(f'Page spill: expected {expected}, got {doc.page}; inspect build record')
    if [v['page'] for v in doc.headings] != list(range(1, expected + 1)):
        raise RuntimeError('Heading/page alignment mismatch')
    print(json.dumps({'pdf': str(args.output), 'pages': doc.page, 'sha256': record['pdf_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
