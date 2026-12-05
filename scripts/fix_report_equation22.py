"""Repair only the malformed equation in the user's edited desktop PDF."""
from pathlib import Path
import sys, shutil, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/report-equation-layout-fix'
sys.path.insert(0,str(OUT/'python-libs'))
import pymupdf as fitz
import numpy as np

source=Path('C:/Users/jwf19/Desktop/多资产配置风险管理研究报告_v1.4.pdf')
backup=OUT/'original-desktop.pdf'
if not backup.exists():shutil.copy2(source,backup)
doc=fitz.open(backup);equation=fitz.open(OUT/'equation.pdf');page=doc[8]
assert '共同风险参照由' in page.get_text()
rects=[fitz.Rect(148,758,526,780),fitz.Rect(470.5,729.8,481.2,739.5),fitz.Rect(501.5,729.8,512.2,739.5)]
for rect in rects:page.add_redact_annot(rect,fill=(1,1,1))
page.apply_redactions(images=0,graphics=0)
boxes=[fitz.Rect(b[:4]) for b in equation[0].get_text('blocks')]
y0=min(r.y0 for r in boxes)-1;y1=max(r.y1 for r in boxes)+1
clip=fitz.Rect(70.866,y0,524.4095,y1)
delta=771.0238647460938-54.50800323486328
target=fitz.Rect(clip.x0,y0+delta,clip.x1,y1+delta)
page.show_pdf_page(target,equation,0,clip=clip)
candidate=OUT/'corrected.pdf';doc.save(candidate,garbage=4,deflate=True);doc.close()
old=fitz.open(backup);new=fitz.open(candidate)
assert len(old)==len(new)
changed=[]
for i in range(len(old)):
 a=old[i].get_pixmap(matrix=fitz.Matrix(1,1),alpha=False)
 b=new[i].get_pixmap(matrix=fitz.Matrix(1,1),alpha=False)
 if a.samples!=b.samples:changed.append(i+1)
assert changed==[9],changed
a=np.frombuffer(old[8].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).samples,dtype=np.uint8).copy()
pix=new[8].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
b=np.frombuffer(pix.samples,dtype=np.uint8)
diff=np.any(a.reshape(pix.height,pix.width,3)!=b.reshape(pix.height,pix.width,3),axis=2)
mask=np.zeros(diff.shape,dtype=bool)
for r in [*rects,target]:
 mask[max(0,int(r.y0*2)-3):int(r.y1*2)+4,max(0,int(r.x0*2)-3):int(r.x1*2)+4]=True
assert not np.any(diff & ~mask),'unrelated content changed'
new[8].get_pixmap(matrix=fitz.Matrix(1.5,1.5),clip=fitz.Rect(60,640,535,795)).save(OUT/'after-detail.png')
evidence=dict(source=str(source),pages=len(new),changed_pages=changed,outside_equation_pixel_changes=0,
 source_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(),corrected_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
 preserved='all text and figures outside equation 22 and its detached superscripts')
(OUT/'validation.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(evidence,ensure_ascii=True))
