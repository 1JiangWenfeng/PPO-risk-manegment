from pathlib import Path
import sys,re,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'artifacts/report-equation-layout-fix/python-libs'))
sys.path.append('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/Lib/site-packages')
import pymupdf as f
import numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream,ByteStringObject,TextStringObject
out=ROOT/'artifacts/report-semicolon-1130-v2';out.mkdir(exist_ok=True)
source=Path('C:/Users/jwf19/Desktop/最新版1130_v2.pdf')
backup=out/'original.pdf'
if not backup.exists():shutil.copy2(source,backup)
d=f.open(backup);reader=PdfReader(backup)
maps={};rectangles={};count=0
for n,p in enumerate(d):
 rectangles[n]=[f.Rect(c['bbox']) for b in p.get_text('rawdict')['blocks'] for l in b.get('lines',[]) for s in l['spans'] for c in s['chars'] if c['c']=='；']
 fontmap={}
 for x,ext,kind,name,key,encoding in p.get_fonts():
  typ,ref=d.xref_get_key(x,'ToUnicode')
  if typ!='xref':continue
  cmap=d.xref_stream(int(ref.split()[0])).decode()
  match=re.search(r'<([0-9A-Fa-f]+)>\s*<FF1B>',cmap)
  if not match:continue
  comma=re.search(r'<([0-9A-Fa-f]+)>\s*<FF0C>',cmap);assert comma
  fontmap['/'+key]=(bytes.fromhex(match[1]),bytes.fromhex(comma[1]))
 if not rectangles[n]:continue
 stream=ContentStream(reader.pages[n].get_contents(),reader);active=None;changed=0
 def convert(obj):
  global count,changed
  if active not in fontmap or not isinstance(obj,(ByteStringObject,TextStringObject)):return obj
  raw=obj.original_bytes if isinstance(obj,TextStringObject) else bytes(obj)
  before,after=fontmap[active];hits=raw.count(before)
  changed+=hits;count+=hits
  return ByteStringObject(raw.replace(before,after))
 for operands,operator in stream.operations:
  if operator==b'Tf':active=str(operands[0])
  elif operator in (b'Tj',b"'",b'"'):operands[-1]=convert(operands[-1])
  elif operator==b'TJ':
   for i,value in enumerate(operands[0]):operands[0][i]=convert(value)
 assert changed==len(rectangles[n]),(n,changed,len(rectangles[n]))
 xref=d.get_new_xref();d.update_object(xref,'<<>>');d.update_stream(xref,stream.get_data());p.set_contents(xref)
assert count==52
candidate=out/'corrected.pdf';d.save(candidate,garbage=4,deflate=True);d.close()
old=f.open(backup);new=f.open(candidate);assert len(new)==len(old)==24
changedpages=[]
for n,(a,b) in enumerate(zip(old,new)):
 assert b.get_text()==a.get_text().replace('；','，'),('text differs',n)
 p=a.get_pixmap(matrix=f.Matrix(2,2),alpha=False);q=b.get_pixmap(matrix=f.Matrix(2,2),alpha=False)
 if p.samples==q.samples:continue
 changedpages.append(n+1)
 diff=np.any(np.frombuffer(p.samples,dtype=np.uint8).reshape(p.height,p.width,3)!=np.frombuffer(q.samples,dtype=np.uint8).reshape(q.height,q.width,3),axis=2)
 mask=np.zeros(diff.shape,dtype=bool)
 for r in rectangles[n]:mask[int(r.y0*2)-2:int(r.y1*2)+3,int(r.x0*2)-2:int(r.x1*2)+3]=True
 assert not np.any(diff & ~mask),('unexpected image change',n)
 if n in [1,3,8]:
  r=rectangles[n][0];clip=f.Rect(max(0,r.x0-90),r.y0-12,min(b.rect.width,r.x1+90),r.y1+12)
  b.get_pixmap(matrix=f.Matrix(2,2),clip=clip).save(out/f'preview-{n+1}.png')
e=dict(source=str(source),source_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(),corrected_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),replacements=count,pages=len(new),changed_pages=changedpages,other_text_unchanged=True,outside_punctuation_pixel_changes=0)
(out/'validation.json').write_text(json.dumps(e,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(e,ensure_ascii=True))
