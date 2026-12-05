from pathlib import Path
import re,json,hashlib,sys
import pdfplumber,pypdfium2 as pdfium
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
tag=sys.argv[1] if len(sys.argv)>1 else 'tenbp-benchmark'
assert tag in ['tenbp-benchmark','a500','drawio']
OUT=ROOT/('artifacts/report-v14-'+tag)
SRC=ROOT/('docs/reports/multiasset-risk-v14-'+tag)
pdf=OUT/'main.pdf'
sections=['引言','文献综述','理论基础','模型框架设计','数据与实验设计','实证结果','结论与展望','参考文献']
current='1 引言';mapping={};issues=[];texts=[]
with pdfplumber.open(pdf) as d:
    for i,p in enumerate(d.pages,1):
        t=p.extract_text() or '';texts.append(t);lines=t.splitlines()
        body=lines[1:] if i>1 else lines
        def section(s):
            if s=='参考文献':return s
            return s if re.fullmatch(r'[1-7] (?:'+ '|'.join(sections[:-1])+')',s) else None
        if body and section(body[0]):current=body[0]
        mapping[i]=current
        for line in body:
            if section(line):current=line
        bad=[c for c in p.chars if c['x0']<65 or c['x1']>533 or c['top']<35 or c['bottom']>808]
        if bad:issues.append({'page':i,'chars':''.join(c['text'] for c in bad)})
        print(i,len(t),lines[:2])
(OUT/'pdf-text.txt').write_text('\n\n'.join(texts),encoding='utf-8')
header='\n'.join(r'\expandafter\def\csname reportheader@'+str(i)+r'\endcsname{'+v+'}' for i,v in mapping.items())
header+='\n'+r'\newcommand{\reportheader}{\csname reportheader@\thepage\endcsname}'+'\n'
(SRC/'headers.tex').write_text(header,encoding='utf-8')
joined='\n'.join(texts)
for val in ['31.49%','22.36%','18.89%','11.09%','1.0287','1.4208','1.9176','1.2994','4.9791%','2.2191%','1.4015%','1.2878%']:
    assert val in joined,val
if tag in ['a500','drawio']:
    for val in ['31.64%','10.96%','0.6102','2.9189%','16.08%']:assert val in joined,val
assert not re.search(r'每边\s*5\s*bp|1\.8345|八项数值因子',joined)
assert not issues,issues
doc=pdfium.PdfDocument(pdf)
for start in range(0,len(doc),6):
    sheet=Image.new('RGB',(900,1280),'#dddddd');draw=ImageDraw.Draw(sheet)
    for slot,j in enumerate(range(start,min(start+6,len(doc)))):
        im=doc[j].render(scale=.48).to_pil();im.thumbnail((290,600))
        x=(slot%3)*300;y=(slot//3)*640
        sheet.paste(im,(x,y+24));draw.text((x+5,y+5),str(j+1),fill='black')
    sheet.save(OUT/f'pages-{start+1}-{min(start+6,len(doc))}.png')
(OUT/'pdf-check.json').write_text(json.dumps(dict(pages=len(texts),headers=mapping,bounds_issues=issues,metrics_checked=True),ensure_ascii=False,indent=2),encoding='utf-8')
