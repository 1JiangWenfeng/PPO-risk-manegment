"""Inspect generated PDF and make contact sheets for editorial review."""
from pathlib import Path
import json,re
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
OUT=REPO/'artifacts/report-balanced-v13'
pdf=OUT/'main.pdf'
texts=[]
pages=[]
with pdfplumber.open(pdf) as doc:
    for i,p in enumerate(doc.pages,1):
        text=p.extract_text() or ''
        texts.append(text)
        chars=p.chars
        outside=[c['text'] for c in chars if c['x0']<65 or c['x1']>533 or c['top']<35 or c['bottom']>808]
        pages.append(dict(page=i,characters=len(chars),outside=outside,
                          text_bottom=max((c['bottom'] for c in chars),default=0),
                          headline=text.splitlines()[:2]))
all_text='\n'.join(texts)
for phrase in ['1.8345','1.4335','56.83%','72.95%','1.4266%','2.2364%',
               '32,903','62','128','五状态','三状态','71.33%','36.21%']:
    assert phrase in all_text, phrase
for old in ['1.6272','53.10%','28.08%','75.52%','68.04%','Q5','A500','511010','篮子','账户','资金','??']:
    assert old not in all_text,old
assert len(texts)==21
assert all(not p['outside'] for p in pages), [p for p in pages if p['outside']]
log=(OUT/'main.log').read_text(encoding='utf-8',errors='replace')
for token in ['Overfull','Missing character','undefined references','undefined on input','multiply defined']:
    assert token not in log,token
(OUT/'final-text.txt').write_text('\n\n'.join(f'PAGE {i}\n{t}' for i,t in enumerate(texts,1)),encoding='utf-8')
(OUT/'layout-check.json').write_text(json.dumps({'pages':pages,'checks_passed':True},ensure_ascii=False,indent=2),encoding='utf-8')
doc=pdfium.PdfDocument(pdf)
for start in range(0,len(doc),8):
    sheet=Image.new('RGB',(800,4*586),'#ddd')
    draw=ImageDraw.Draw(sheet)
    for i in range(start,min(start+8,len(doc))):
        image=doc[i].render(scale=0.64).to_pil().convert('RGB')
        x=((i-start)%2)*400+9;y=((i-start)//2)*586+25
        sheet.paste(image,(x,y));draw.text((x,y-20),f'Page {i+1}',fill='black')
    sheet.save(OUT/f'contact-{start//8+1}.png')
for i in [0,6,9,15,19,20]:
    doc[i].render(scale=1.5).to_pil().save(OUT/f'page-{i+1}.png')
print('PASS:',len(doc),'pages; expected metrics, terminology, page bounds and cross-references.')
