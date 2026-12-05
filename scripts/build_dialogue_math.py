from pathlib import Path
import json,re,hashlib,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/deliverables/项目问答原文记录_20261201'
MATH=OUT/'math';MATH.mkdir(exist_ok=True)
PAT=r'\\\[(.*?)\\\]|\\\((.*?)\\\)|\$\$(.*?)\$\$'
ms=json.loads((OUT/'messages.json').read_text(encoding='utf8'))
forms=list(dict.fromkeys(next(v for v in z.groups() if v is not None).strip() for m in ms for z in re.finditer(PAT,m['text'],re.S)))
(MATH/'formulas.json').write_text(json.dumps(forms,ensure_ascii=False),encoding='utf8')
tex=r'''\documentclass[10pt]{article}
\usepackage[paperwidth=300mm,paperheight=160mm,margin=10mm]{geometry}
\usepackage{fontspec,xeCJK,amsmath,amssymb}
\setmainfont{Times New Roman}
\setCJKmainfont{SimSun}
\pagestyle{empty}
\begin{document}
'''
for f in forms:
    normalized=f.rstrip('\\').rstrip().replace('\\_', '_')
    normalized=re.sub(r'[\u3400-\u9fff]+',lambda m:r'\text{'+m.group(0)+'}',normalized)
    tex+=r'\noindent $\displaystyle '+normalized+r'$\par\vfill\null\newpage'+'\n'
tex+=r'\end{document}'
(MATH/'formulas.tex').write_text(tex,encoding='utf8')
if '--prepare' in sys.argv:print('prepared',len(forms));raise SystemExit(0)
import pypdfium2 as pdfium
from PIL import Image,ImageChops
pdf=pdfium.PdfDocument(MATH/'formulas.pdf');assert len(pdf)==len(forms),(len(pdf),len(forms))
lookup={}
for i,f in enumerate(forms):
    img=pdf[i].render(scale=3).to_pil().convert('RGB')
    diff=ImageChops.difference(img,Image.new('RGB',img.size,'white'));box=diff.getbbox()
    if not box:continue
    box=(max(0,box[0]-3),max(0,box[1]-3),min(img.width,box[2]+3),min(img.height,box[3]+3))
    crop=img.crop(box);name=hashlib.sha256(f.encode()).hexdigest()[:24]+'.png';crop.save(MATH/name)
    lookup[f]={'file':str(MATH/name),'width_pt':crop.width/3,'height_pt':crop.height/3}
(MATH/'lookup.json').write_text(json.dumps(lookup,ensure_ascii=False),encoding='utf8');print('rendered',len(lookup))
