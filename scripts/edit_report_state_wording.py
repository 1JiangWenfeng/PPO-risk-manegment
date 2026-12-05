from pathlib import Path
import sys, json, hashlib, re, shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'artifacts/report-equation-layout-fix/python-libs'))
import pymupdf as f
import numpy as np
out=ROOT/'artifacts/report-state-wording';out.mkdir(exist_ok=True)
source=Path('C:/Users/jwf19/Desktop/多资产配置风险管理研究报告_v1.4.pdf')
backup=out/'original.pdf'
if not backup.exists():shutil.copy2(source,backup)
d=f.open(backup);glyphs={}
for p in d:
 for span in p.get_texttrace():
  if span['font'] not in ['FandolSong-Regular','LMRoman10-Regular']:continue
  for u,g,origin,bbox in span['chars']:
   glyphs[(span['font'],chr(u))]=(g,(bbox[2]-bbox[0])/span['size'])
def draw(p,text,x,y,size,justify=None):
 entries=[]
 for c in text:
  font='FandolSong-Regular' if ord(c)>127 else 'LMRoman10-Regular'
  if c==' ':entries.append((None,size/3));continue
  g,w=glyphs[(font,c)];entries.append((('F3' if ord(c)>127 else 'F7',g),size*w))
 total=sum(w for _,w in entries);extra=(justify-total)/(len(entries)-1) if justify else 0
 assert not justify or extra>=-0.01,(text,total,justify)
 ops=['q 0 g']
 for val,w in entries:
  if val:
   font,g=val;ops.append(f'BT /{font} {size:.8f} Tf 1 0 0 1 {x:.8f} {p.rect.height-y:.8f} Tm <{g:04X}> Tj ET')
  x+=w+extra
 ops.append('Q');xref=d.get_new_xref();d.update_object(xref,'<<>>');d.update_stream(xref,'\n'.join(ops).encode())
 old=p.get_contents()
 d.xref_set_key(p.xref,'Contents','['+' '.join(f'{v} 0 R' for v in old+[xref])+']')
rects={6:[f.Rect(70,512,525,543),f.Rect(506.9,744.8,519,757),f.Rect(70,761.8,369,774)],7:[f.Rect(208,245,466,256.2)]}
for n,rs in rects.items():
 p=d[n]
 for r in rs:p.add_redact_annot(r,fill=(1,1,1))
 p.apply_redactions(images=0,graphics=0)
p=d[6];s=10.909099578857422
draw(p,'五状态 HMM 决定配置建议，共同风险预算采用 HMM 市场状态参照。前者表达',92.683998,522.007996,s,524.40948-92.683998)
draw(p,'投资倾向，后者提供统一风险标准；调整偏好不会自动放宽风险上限。',70.865997,538.944996,s)
draw(p,'以',507.523285,754.087891,s)
draw(p,'市场状态概率作为风险信息输入。',70.865906,771.024902,s)
draw(d[7],'市场状态概率、参照股票比例、单股上限与 CVaR 预算。',208.55304,253.567001,9.962599754333496)
candidate=out/'corrected.pdf';d.save(candidate,garbage=4,deflate=True);d.close()
old=f.open(backup);new=f.open(candidate)
assert len(new)==len(old)==22
assert '三状态' not in ''.join(p.get_text() for p in new)
changed=[]
for i in range(len(old)):
 a=old[i].get_pixmap(matrix=f.Matrix(2,2),alpha=False);b=new[i].get_pixmap(matrix=f.Matrix(2,2),alpha=False)
 if a.samples==b.samples:continue
 changed.append(i+1)
 diff=np.any(np.frombuffer(a.samples,dtype=np.uint8).reshape(a.height,a.width,3)!=np.frombuffer(b.samples,dtype=np.uint8).reshape(b.height,b.width,3),axis=2)
 mask=np.zeros(diff.shape,dtype=bool)
 for r in rects[i]:mask[int(r.y0*2)-3:int(r.y1*2)+4,int(r.x0*2)-3:int(r.x1*2)+4]=True
 assert not np.any(diff & ~mask),(i,'unexpected pixel changes')
assert changed==[7,8]
for n,r in [(6,f.Rect(65,505,530,545)),(6,f.Rect(65,740,530,779)),(7,f.Rect(65,230,530,268))]:
 new[n].get_pixmap(matrix=f.Matrix(2,2),clip=r).save(out/f'preview-{n+1}-{int(r.y0)}.png')
e={'source':str(source),'source_sha256':hashlib.sha256(backup.read_bytes()).hexdigest(),'corrected_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'changed_pages':changed,'pages':len(new),'outside_edit_regions_pixel_changes':0,'scope':'Only three approved neutral wording replacements; no model, metric, or other content changes.'}
(out/'validation.json').write_text(json.dumps(e,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(e,ensure_ascii=True))
