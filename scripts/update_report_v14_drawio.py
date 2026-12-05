"""Generate editable draw.io diagrams and vector figures for report v1.4."""
from dataclasses import dataclass
from html import escape
import json
from math import atan2, cos, sin
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree as ET

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/reports/multiasset-risk-v14-a500'
DEST = ROOT / 'docs/reports/multiasset-risk-v14-drawio'
EVIDENCE = ROOT / 'artifacts/report-v14-drawio'
WIDTH = 720
INK = '#22384A'
MUTED = '#465A69'
LINE = '#536C7E'
PALETTE = {
    'blue': ('#EEF3F8', '#829BB4'),
    'teal': ('#E8F4F1', '#639C91'),
    'sand': ('#F8F3E8', '#B39A67'),
    'gray': ('#F1F3F5', '#9BAAB5'),
}


@dataclass(frozen=True)
class Node:
    key: str
    x: int
    y: int
    w: int
    h: int
    title: str
    lines: tuple[str, ...]
    color: str = 'blue'

    def anchor(self, ratio):
        return (self.x + self.w * ratio[0], self.y + self.h * ratio[1])


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    exit: tuple[float, float] = (.5, 1)
    entry: tuple[float, float] = (.5, 0)
    bends: tuple[tuple[int, int], ...] = ()
    dashed: bool = False


def diagram(filename, title, height, nodes, edges):
    by_id = {node.key: node for node in nodes}
    assert len(by_id) == len(nodes)
    mxfile = ET.Element('mxfile', host='app.diagrams.net', type='device')
    page = ET.SubElement(mxfile, 'diagram', id=filename, name=title)
    model = ET.SubElement(page, 'mxGraphModel', page='1', pageScale='1',
                          pageWidth=str(WIDTH), pageHeight=str(height), grid='0')
    root = ET.SubElement(model, 'root')
    ET.SubElement(root, 'mxCell', id='0')
    ET.SubElement(root, 'mxCell', id='1', parent='0')

    figure_dir = DEST / 'figures'
    pdf_path = figure_dir / f'{filename}.pdf'
    pdf = Canvas(str(pdf_path), pagesize=(WIDTH, height), invariant=True)
    pdf.setTitle(title)
    for node in nodes:
        char_widths = pdfmetrics.getFont('SimHei').face.charWidths
        assert all(ord(char) in char_widths for label in (node.title, *node.lines) for char in label), node.key
        fill, border = PALETTE[node.color]
        label = f'<b>{escape(node.title)}</b>'
        for line in node.lines:
            label += f'<br><span style="font-size:15px;color:{MUTED}">{escape(line)}</span>'
        cell = ET.SubElement(root, 'mxCell', id=node.key, value=label, vertex='1', parent='1',
            style=f'rounded=1;absoluteArcSize=1;arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};'
                  f'strokeColor={border};strokeWidth=1.2;fontColor={INK};fontFamily=SimHei;fontSize=18;')
        ET.SubElement(cell, 'mxGeometry', x=str(node.x), y=str(node.y), width=str(node.w),
                      height=str(node.h), **{'as': 'geometry'})

    for index, edge in enumerate(edges, 1):
        cell = ET.SubElement(root, 'mxCell', id=f'e{index}', edge='1', parent='1',
            source=edge.source, target=edge.target,
            style=f'edgeStyle=orthogonalEdgeStyle;html=1;endArrow=block;endFill=1;endSize=7;'
                  f'strokeColor={LINE};strokeWidth=1.6;dashed={int(edge.dashed)};'
                  f'exitX={edge.exit[0]};exitY={edge.exit[1]};entryX={edge.entry[0]};entryY={edge.entry[1]};')
        geom = ET.SubElement(cell, 'mxGeometry', relative='1', **{'as': 'geometry'})
        if edge.bends:
            array = ET.SubElement(geom, 'Array', **{'as': 'points'})
            for x, y in edge.bends:
                ET.SubElement(array, 'mxPoint', x=str(x), y=str(y))
        points = [by_id[edge.source].anchor(edge.exit), *edge.bends, by_id[edge.target].anchor(edge.entry)]
        path = pdf.beginPath()
        path.moveTo(points[0][0], height - points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, height - y)
        pdf.setStrokeColor(HexColor(LINE))
        pdf.setLineWidth(1.6)
        pdf.setDash([5, 4] if edge.dashed else [])
        pdf.drawPath(path, stroke=1)
        x, y = points[-1]
        a = atan2(y - points[-2][1], x - points[-2][0])
        head = pdf.beginPath()
        head.moveTo(x, height - y)
        for side in (-1, 1):
            theta = a + side * .48
            head.lineTo(x - 8 * cos(theta), height - y + 8 * sin(theta))
        head.close()
        pdf.setFillColor(HexColor(LINE))
        pdf.drawPath(head, fill=1, stroke=0)

    pdf.setDash([])
    for node in nodes:
        fill, border = PALETTE[node.color]
        pdf.setFillColor(HexColor(fill))
        pdf.setStrokeColor(HexColor(border))
        pdf.setLineWidth(1.2)
        pdf.roundRect(node.x, height-node.y-node.h, node.w, node.h, 6, fill=1, stroke=1)
        center = node.x + node.w / 2
        title_y = height-node.y-node.h/2 + 10*len(node.lines)-6
        pdf.setFont('SimHei', 18)
        pdf.setFillColor(HexColor(INK))
        assert pdf.stringWidth(node.title, 'SimHei', 18) < node.w - 12, node.title
        pdf.drawCentredString(center, title_y, node.title)
        pdf.setFont('SimHei', 15)
        pdf.setFillColor(HexColor(MUTED))
        for i, line in enumerate(node.lines, 1):
            assert pdf.stringWidth(line, 'SimHei', 15) < node.w - 12, line
            pdf.drawCentredString(center, title_y-20*i, line)
    pdf.save()
    ET.indent(mxfile)
    ET.ElementTree(mxfile).write(figure_dir / f'{filename}.drawio', encoding='utf-8', xml_declaration=True)
    with pdfium.PdfDocument(pdf_path) as doc:
        doc[0].render(scale=2).to_pil().save(figure_dir / f'{filename}.png')


def generate():
    pdfmetrics.registerFont(TTFont('SimHei', 'C:/Windows/Fonts/simhei.ttf'))
    diagram('architecture', '多资产配置流程', 347, [
        Node('stocks', 12, 9, 216, 65, '股票因子评分', ('筛选得分前 20% 的股票',)),
        Node('bonds', 252, 9, 216, 65, '国债因子排序', ('筛选得分前 20% 的期次',)),
        Node('other', 492, 9, 216, 65, '黄金与现金', ('Au99.99 与现金直接参与',)),
        Node('proposal', 12, 100, 696, 60, '配置建议', ('HMM 或 PPO 给出股票、国债、黄金与现金的建议比例',), 'teal'),
        Node('classrisk', 12, 188, 329, 68, '第一步 · 确定四类权重', ('满足 CVaR、换手与集中度约束',), 'sand'),
        Node('bucketrisk', 379, 188, 329, 68, '第二步 · 调整股票分组', ('保持各类总权重，优化股票组间比例',), 'sand'),
        Node('review', 12, 282, 696, 56, '组合评价', ('收益、实际持仓与尾部风险',), 'gray'),
    ], [Edge('stocks', 'proposal', entry=(108/696,0)), Edge('bonds','proposal'),
        Edge('other','proposal',entry=(588/696,0)), Edge('proposal','classrisk',exit=(164.5/696,1)),
        Edge('classrisk','bucketrisk',(1,.5),(0,.5)), Edge('bucketrisk','review',entry=(531.5/696,0))])

    diagram('network', 'PPO-CVaR结构', 444, [
        Node('state', 12, 20, 206, 87, '62 维状态输入', ('市场与资产池 42 + 组合 20', '按训练期统计量标准化')),
        Node('actor', 257, 20, 206, 87, '策略网络 Actor', ('128 → 64 → 3', 'Tanh · 高斯原始动作'), 'teal'),
        Node('weights', 502, 20, 206, 87, '四类建议比例', ('Softmax 映射', '现金对应的数值为 0'), 'teal'),
        Node('critic', 12, 183, 206, 87, '价值网络 Critic', ('128 → 64 → 1', 'Tanh · 估计状态价值')),
        Node('feedback', 257, 183, 206, 87, '收益与风险反馈', ('净收益与新增回撤 → 奖励', '最新持仓 → 下一状态'), 'gray'),
        Node('risk', 502, 183, 206, 87, '独立 CVaR 约束层', ('两步调整配置比例', '执行后形成实际持仓'), 'sand'),
        Node('update', 257, 338, 206, 92, 'PPO 训练更新', ('按原始动作概率与优势更新', '共同训练 Actor 和 Critic')),
    ], [Edge('state','actor',(1,.5),(0,.5)), Edge('actor','weights',(1,.5),(0,.5)),
        Edge('state','critic',(.5,1),(.5,0)), Edge('weights','risk'), Edge('risk','feedback',(0,.5),(1,.5)),
        Edge('feedback','state',(.5,0),(.78,1),((360,135),(172.68,135)),True),
        Edge('feedback','update'), Edge('critic','update',(.5,1),(0,.5),((115,384),))])

    diagram('timeline', '信息与交易时序', 102, [
        Node('cutoff', 12, 9, 208, 84, 't-1 · 信息截止', ('历史行情与组合状态', '估计市场状态与风险')),
        Node('signal', 256, 9, 208, 84, 't · 形成配置决策', ('给出各类建议比例', '按风险约束确定目标'), 'teal'),
        Node('execute', 500, 9, 208, 84, 't+1 · 调整组合', ('在下一共同交易日执行', '跟踪持有收益与风险'), 'sand'),
    ], [Edge('cutoff','signal',(1,.5),(0,.5)), Edge('signal','execute',(1,.5),(0,.5))])


def replace_figure(file, label, image, size):
    path = DEST / file
    text = path.read_text(encoding='utf-8')
    pattern = r'(\\begin\{tikzpicture\}.*?\\end\{tikzpicture\})(\n\\caption\{[^\n]+\}\\label\{fig:' + label + r'\})'
    result, count = re.subn(pattern, lambda m: rf'\includegraphics[width={size}\textwidth]{{figures/{image}.pdf}}'+m[2], text, count=1, flags=re.S)
    assert count == 1
    path.write_text(result, encoding='utf-8')


if __name__ == '__main__':
    EVIDENCE.mkdir(exist_ok=False)
    shutil.copytree(SOURCE, DEST)
    generate()
    replace_figure('methods.tex', 'architecture', 'architecture', '.96')
    replace_figure('experiment.tex', 'timeline', 'timeline', '.96')
    (DEST/'headers.tex').write_text(r'\newcommand{\reportheader}{\rightmark}'+'\n',encoding='utf-8')
    (DEST/'diagram-sources.json').write_text(json.dumps({
        'skill': 'drawio', 'format': 'native draw.io XML', 'pdf_renderer': 'ReportLab',
        'figures': ['architecture','network','timeline']},indent=2)+'\n',encoding='utf-8')
