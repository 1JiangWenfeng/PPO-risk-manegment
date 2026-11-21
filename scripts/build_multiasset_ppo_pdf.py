"""Build the multi-asset PPO proposal PDF; does not run a financial experiment."""
import hashlib
import json
import math
from pathlib import Path

import build_model_architecture_pdf as base
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, KeepTogether, Paragraph, Spacer

ROOT = Path(__file__).resolve().parents[1]
TITLE = '多资产PPO风险管理系统方案架构'
ORIGINAL_DIAGRAM = base.make_diagram
ORIGINAL_RICH = base.rich


def linked_rich(text):
    if text.startswith('https://') and ' ' not in text:
        safe = ORIGINAL_RICH(text)
        return f'<link href="{safe}" color="#087F83">{safe}</link>'
    return ORIGINAL_RICH(text)


class Architecture(Flowable):
    def __init__(self, lines):
        Flowable.__init__(self)
        self.lines = lines
        self.width, self.height = base.CONTENT, 388

    def draw(self):
        c = self.canv
        x, w, h, step = 22, 349, 30, 41
        ys = [self.height - 38 - i * step for i in range(len(self.lines))]
        def arrow(points, color=base.TEAL):
            c.setStrokeColor(color)
            c.setLineWidth(1.15)
            p = c.beginPath()
            p.moveTo(*points[0])
            for point in points[1:]:
                p.lineTo(*point)
            c.drawPath(p)
            ax, ay = points[-2]
            bx, by = points[-1]
            angle = math.atan2(by-ay, bx-ax)
            p = c.beginPath()
            p.moveTo(bx, by)
            for delta in [-0.5, 0.5]:
                p.lineTo(bx-6*math.cos(angle+delta), by-6*math.sin(angle+delta))
            p.close()
            c.setFillColor(color)
            c.drawPath(p, fill=1, stroke=0)
        for i, (line, y) in enumerate(zip(self.lines, ys)):
            dark = i in [4, 5]
            c.setFillColor(base.NAVY if dark else base.PALE)
            c.setStrokeColor(base.LINE)
            c.roundRect(x, y, w, h, 4, fill=1, stroke=1)
            c.setFillColor(colors.white if dark else base.INK)
            c.setFont('YaHeiBold' if dark else 'YaHei', 9.1)
            c.drawCentredString(x+w/2, y+11, line)
            if i < len(ys)-1:
                arrow([(x+w/2, y), (x+w/2, ys[i+1]+h)])
        # Account feedback returns to the state encoder through the left edge.
        arrow([(x, ys[8]+h/2), (6, ys[8]+h/2), (6, ys[3]+h/2), (x, ys[3]+h/2)])
        # Monitoring observes execution and sends pre-agreed responses to risk.
        rx, rw, ry = 392, 104, ys[6]-17
        c.setFillColor(colors.HexColor('#DDF0ED'))
        c.roundRect(rx, ry, rw, 66, 4, fill=1, stroke=0)
        c.setFillColor(base.TEAL)
        c.setFont('YaHeiBold', 9.1)
        c.drawCentredString(rx+rw/2, ry+44, '持续监测与预警')
        c.setFont('YaHei', 8.4)
        c.drawCentredString(rx+rw/2, ry+28, '异常处置 / 事件记录')
        c.drawCentredString(rx+rw/2, ry+13, '独立于模型重训')
        arrow([(x+w, ys[7]+h/2), (rx+rw/2, ys[7]+h/2), (rx+rw/2, ry)])
        arrow([(rx+rw/2, ry+66), (rx+rw/2, ys[5]+h/2), (x+w, ys[5]+h/2)])


def diagram(lines, styles):
    if len(lines) == 9 and lines[0].startswith('多资产行情'):
        return KeepTogether([Architecture(lines), Spacer(1, 12)])
    return ORIGINAL_DIAGRAM(lines, styles)


class Proposal(base.Handbook):
    def page_header(self, canvas, doc):
        canvas.saveState()
        canvas.setFillColor(base.NAVY)
        canvas.rect(0, base.HEIGHT-9, base.WIDTH, 9, fill=1, stroke=0)
        if doc.page > 1:
            canvas.setFont('YaHei', 8)
            canvas.setFillColor(base.MUTED)
            canvas.drawString(base.MARGIN, base.HEIGHT-34, '多资产 PPO · 方案架构与实施讨论')
            canvas.drawRightString(base.WIDTH-base.MARGIN, base.HEIGHT-34, '2026.11.21 / 设计提案')
            canvas.setStrokeColor(base.LINE)
            canvas.line(base.MARGIN, base.HEIGHT-43, base.WIDTH-base.MARGIN, base.HEIGHT-43)
        canvas.restoreState()

    def page_footer(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(base.LINE)
        canvas.line(base.MARGIN, 39, base.WIDTH-base.MARGIN, 39)
        canvas.setFillColor(base.MUTED)
        canvas.setFont('YaHei', 8)
        canvas.drawString(base.MARGIN, 25, '方案讨论稿 · 不代表新增训练、系统上线或交易授权')
        canvas.setFont('YaHeiBold', 9)
        canvas.drawRightString(base.WIDTH-base.MARGIN, 25, f'{doc.page:02d}')
        canvas.restoreState()


def main():
    for name, font in [('YaHei', 'msyh.ttc'), ('YaHeiBold', 'msyhbd.ttc')]:
        pdfmetrics.registerFont(TTFont(name, 'C:/Windows/Fonts/'+font, subfontIndex=0))
    pdfmetrics.registerFontFamily('YaHei', normal='YaHei', bold='YaHeiBold', italic='YaHei', boldItalic='YaHeiBold')
    base.TITLE = TITLE
    base.make_diagram = diagram
    base.rich = linked_rich
    source = ROOT / 'docs' / (TITLE+'.md')
    output = ROOT / 'artifacts/deliverables' / (TITLE+'.pdf')
    evidence = ROOT / 'artifacts/documentation/20261121-multiasset-ppo'
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    raw = source.read_bytes()
    st = base.styles()
    flow = base.parse_md(raw.decode('utf-8'), st)
    flow[0] = base.Ribbon('多资产配置 / ARCHITECTURE PROPOSAL')
    doc = Proposal(str(output), invariant=1, pageCompression=1)
    doc.subject = '因子模型、低维PPO、独立风险引擎、期权及自动预警方案'
    doc.build(flow)
    assert doc.page == 12 and [x['page'] for x in doc.headings] == list(range(1,13))
    record = {'pages': doc.page, 'headings': doc.headings, 'source_sha256': hashlib.sha256(raw).hexdigest(),
              'pdf_sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'pdf': str(output),
              'research_executed': False, 'status': 'design_proposal'}
    (evidence/'build.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
