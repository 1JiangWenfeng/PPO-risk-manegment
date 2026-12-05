"""Change only the two Word-specified risk labels; keep original plot geometry."""
from pathlib import Path
from io import BytesIO
import json
import pdfplumber
from pypdf import PdfReader,PdfWriter
from pypdf.generic import ContentStream
from reportlab.pdfgen import canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'docs/reports/multiasset-risk-balanced-v13/figures'
DST=ROOT/'docs/reports/multiasset-risk-v14-word-revision/figures'
pdfmetrics.registerFont(TTFont('CN',r'C:\Windows\Fonts\msyh.ttc',subfontIndex=0))
records=[]
for name,target,new in [('annual','(b) 日CVaR95 / %','(b) 实现日 CVaR0.95 / %'),
                        ('daily_cvar','日终情景 CVaR','日终持仓情景 CVaR')]:
    reader=PdfWriter(clone_from=SRC/(name+'.pdf'));page=reader.pages[0]
    stream=ContentStream(page.get_contents(),reader);out=[];block=None;removed=0
    for operands,op in stream.operations:
        if op==b'BT':block=[]
        if block is None:out.append((operands,op));continue
        block.append((operands,op))
        if op==b'ET':
            chunks=[]
            for values,operator in block:
                if operator==b'TJ':
                    for val in values[0]:
                        if isinstance(val,str):chunks.append(val.original_bytes)
                        elif isinstance(val,bytes):chunks.append(val)
            text=b''.join(chunks).decode('utf-16-be')
            if text==target:removed+=1
            else:out.extend(block)
            block=None
    assert removed==1,(name,removed)
    stream.operations=out;page.replace_contents(stream)
    with pdfplumber.open(SRC/(name+'.pdf')) as doc:
        pg=doc.pages[0]
        word=next(w for w in pg.extract_words() if w['text']==('日CVaR95' if name=='annual' else '日终情景'))
        chars=[c for c in pg.chars if abs(c['top']-word['top'])<.01]
        # Annual line also holds panels a/c; isolate only b title.
        chars=[c for c in chars if (200<c['x0']<340 if name=='annual' else 120<c['x0']<180)]
        size=10 if name=='annual' else 8
        x=min(c['x0'] for c in chars);right=max(c['x1'] for c in chars)
        baseline=pg.height-max(c['bottom'] for c in chars)-pdfmetrics.getFont('CN').face.descent*size/1000
        width,height=pg.width,pg.height
    overlay=BytesIO();c=canvas.Canvas(overlay,pagesize=(width,height));c.setFont('CN',size)
    if name=='annual':
        # Keep confidence level as a subscript, matching the revised body notation.
        prefix='(b) 实现日 CVaR';suffix=' / %';sub='0.95'
        total=pdfmetrics.stringWidth(prefix+suffix,'CN',size)+pdfmetrics.stringWidth(sub,'CN',size*.7)
        start=(x+right)/2-total/2
        c.drawString(start,baseline,prefix)
        start+=pdfmetrics.stringWidth(prefix,'CN',size)
        c.setFont('CN',size*.7);c.drawString(start,baseline-size*.25,sub)
        start+=pdfmetrics.stringWidth(sub,'CN',size*.7)
        c.setFont('CN',size);c.drawString(start,baseline,suffix)
    else:
        # The longer wording must stop before the existing next legend handle.
        c.setFont('CN',7)
        c.drawString(x,baseline,new)
    c.save();overlay.seek(0);page.merge_page(PdfReader(overlay).pages[0])
    with (DST/(name+'.pdf')).open('wb') as f:reader.write(f)
    records.append(dict(figure=name,removed_text_blocks=removed,old=target,new=new,plot_geometry='unchanged'))
(ROOT/'artifacts/report-v14-word-revision/figure-edits.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print(records)
