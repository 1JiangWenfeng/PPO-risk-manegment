"""Typeset the verbatim chat export, with local equations and attachments."""
from pathlib import Path
import json,re,html,sys,datetime,hashlib,collections
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate,PageTemplate,Frame,Paragraph,Spacer,PageBreak,Image,LongTable,TableStyle,CondPageBreak
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/deliverables/项目问答原文记录_20261201'
sys.path.append(str(ROOT/'.venvs/q5-replay/Lib/site-packages'))
sys.path.append('D:/python/Lib/site-packages')
from markdown_it import MarkdownIt
MD=MarkdownIt('commonmark',{'html':False}).enable('table')
MESSAGES=json.loads((OUT/'messages.json').read_text(encoding='utf8'))
MANIFEST=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
MATH=json.loads((OUT/'math/lookup.json').read_text(encoding='utf8'))
PAT=re.compile(r'\\\[(.*?)\\\]|\\\((.*?)\\\)|\$\$(.*?)\$\$',re.S)
NAVY=colors.HexColor('#203F57');TEAL=colors.HexColor('#087F83');MUTED=colors.HexColor('#62717D');LINE=colors.HexColor('#D7E1E8')
W,H=A4;CONTENT=W-94
for name,file in [('Body','msyh.ttc'),('Bold','msyhbd.ttc'),('Symbols','seguisym.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Body',boldItalic='Bold')
STYLE={
 'body':ParagraphStyle('body',fontName='Body',fontSize=9.2,leading=15.4,spaceAfter=6,wordWrap='CJK',textColor=colors.HexColor('#26333D')),
 'code':ParagraphStyle('code',fontName='Body',fontSize=8,leading=12,spaceAfter=2,wordWrap='CJK',backColor=colors.HexColor('#F4F6F8'),borderPadding=5),
 'h':ParagraphStyle('h',fontName='Bold',fontSize=10.7,leading=16,spaceBefore=8,spaceAfter=6,keepWithNext=True,textColor=NAVY,wordWrap='CJK'),
 'message':ParagraphStyle('message',fontName='Bold',fontSize=10.2,leading=17,spaceBefore=14,spaceAfter=7,keepWithNext=True,textColor=NAVY,borderWidth=.5,borderColor=LINE,borderPadding=6,backColor=colors.HexColor('#EEF4F7'),wordWrap='CJK'),
 'meta':ParagraphStyle('meta',fontName='Body',fontSize=8,leading=12,spaceAfter=6,textColor=MUTED,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=8.1,leading=12.6,wordWrap='CJK'),
 'title':ParagraphStyle('title',fontName='Bold',fontSize=25,leading=40,textColor=NAVY,spaceAfter=22,wordWrap='CJK'),
 'day':ParagraphStyle('day',fontName='Bold',fontSize=17,leading=26,textColor=NAVY,spaceAfter=15,keepWithNext=True),
}
IMAGES_USED=[];MISSING_IMAGES=[];MESSAGE_PAGES={};DAY_PAGES={};MATH_USED=0

def esc(s):return html.escape(s,quote=True)

def safe_text(s):
    out=[];face=pdfmetrics.getFont('Body').face.charToGlyph;other=pdfmetrics.getFont('Symbols').face.charToGlyph
    for ch in s:
        if ord(ch) not in face and ord(ch) in other:out.append('<font name="Symbols">'+esc(ch)+'</font>')
        else:out.append(esc(ch))
    return ''.join(out)

def math_image(formula,inline=True):
    global MATH_USED
    v=MATH.get(formula.strip())
    if not v:return safe_text(formula)
    MATH_USED+=1
    width,height=v['width_pt'],v['height_pt'];scale=min(1,CONTENT/width)
    if inline:
        scale=min(scale,1.05)
        return f'<img src="{esc(v["file"])}" width="{width*scale:.2f}" height="{height*scale:.2f}" valign="middle"/>'
    return Image(v['file'],width=width*scale,height=height*scale,hAlign='CENTER')

def replace_math(text,forms):
    def fn(m):
        f=next(x for x in m.groups() if x is not None);key=f'QZMATH{len(forms):04d}QZ';forms[key]=f
        return '\n\n'+key+'\n\n' if m.group(2) is None else key
    return PAT.sub(fn,text)

def inline(tokens,forms):
    out=[]
    for t in tokens or []:
        if t.type=='text':
            parts=re.split('(QZMATH[0-9]+QZ)',t.content)
            out.extend(math_image(forms[p]) if p in forms else safe_text(p) for p in parts)
        elif t.type in ('softbreak','hardbreak'):out.append('<br/>')
        elif t.type=='strong_open':out.append('<b>')
        elif t.type=='strong_close':out.append('</b>')
        elif t.type=='em_open':out.append('<i>')
        elif t.type=='em_close':out.append('</i>')
        elif t.type=='code_inline':out.append('<font color="#36556C">'+safe_text(t.content)+'</font>')
        elif t.type=='link_open':
            href=t.attrGet('href') or ''
            out.append('<link href="'+esc(href)+'" color="#216388">')
        elif t.type=='link_close':out.append('</link>')
        elif t.type=='image':out.append('[图片 '+safe_text(t.content)+'] '+safe_text(t.attrGet('src') or ''))
        elif t.type=='html_inline':out.append(safe_text(t.content))
        else:
            if t.content:out.append(safe_text(t.content))
    return ''.join(out)

def para(s,style='body'):
    st=STYLE[style]
    if '<img ' in s:
        st=ParagraphStyle(st.name+'Math',parent=st,wordWrap='LTR',autoLeading='max',splitLongWords=True)
    return Paragraph(s or ' ',st)

def add_image(path):
    try:
        p=Path(path)
        if not p.exists():MISSING_IMAGES.append(path);return []
        with PILImage.open(p) as im:w,h=im.size
        scale=min(CONTENT/w,360/h,1)
        IMAGES_USED.append(str(p))
        return [Spacer(1,6),Image(str(p),width=w*scale,height=h*scale,hAlign='LEFT'),Spacer(1,8)]
    except Exception:
        MISSING_IMAGES.append(path);return []

def body(text):
    forms={};transformed=replace_math(text,forms)
    tokens=MD.parse(transformed);flow=[];i=0;list_stack=[];prefix='';heading=False
    while i<len(tokens):
        t=tokens[i]
        if t.type=='table_open':
            rows=[];row=[];i+=1
            while tokens[i].type!='table_close':
                z=tokens[i]
                if z.type=='tr_open':row=[]
                elif z.type=='inline':row.append(para(inline(z.children,forms),'cell'))
                elif z.type=='tr_close':rows.append(row)
                i+=1
            if rows:
                n=max(map(len,rows));rows=[r+[para('','cell')]*(n-len(r)) for r in rows]
                lengths=[max(8,min(80,max(len(re.sub('<[^>]+>','',r[c].text)) for r in rows))) for c in range(n)]
                weights=[x**.5 for x in lengths];sw=sum(weights);widths=[CONTENT*x/sw for x in weights]
                tab=LongTable(rows,colWidths=widths,repeatRows=1,hAlign='LEFT',splitByRow=1,splitInRow=1)
                tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E5EDF2')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F7F9FA')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEABOVE',(0,0),(-1,0),.7,NAVY),('LINEBELOW',(0,0),(-1,0),.5,LINE),('LINEBELOW',(0,-1),(-1,-1),.5,LINE)]))
                flow.extend([tab,Spacer(1,9)])
        elif t.type in ['fence','code_block']:
            s=t.content
            for k,v in forms.items():s=s.replace(k,v)
            if t.info:flow.append(para(safe_text(t.info),'meta'))
            for line in s.splitlines():flow.append(para(safe_text(line).replace('  ','&#160;&#160;'),'code'))
            flow.append(Spacer(1,5))
        elif t.type in ['bullet_list_open','ordered_list_open']:
            list_stack.append([t.type,int(t.attrGet('start') or 1)])
        elif t.type in ['bullet_list_close','ordered_list_close']:
            if list_stack:list_stack.pop()
        elif t.type=='list_item_open':
            if list_stack:
                a=list_stack[-1];prefix=('• ' if a[0]=='bullet_list_open' else str(a[1])+'. ');a[1]+=1
        elif t.type=='heading_open':heading=True
        elif t.type=='inline':
            if t.content.strip() in forms:
                flow.extend([Spacer(1,4),math_image(forms[t.content.strip()],False),Spacer(1,8)])
            else:flow.append(para(safe_text(prefix)+inline(t.children,forms),'h' if heading else 'body'))
            prefix='';heading=False
            for ch in t.children or []:
                if ch.type=='image':
                    p=ch.attrGet('src') or ''
                    if re.match(r'^[A-Za-z]:[/\\]',p):flow+=add_image(p)
        elif t.type=='html_block':
            flow.append(para(safe_text(t.content)))
        elif t.type=='hr':flow.append(Spacer(1,8))
        i+=1
    return flow

class ArchiveDoc(BaseDocTemplate):
    def __init__(self,path):
        super().__init__(str(path),pagesize=A4,leftMargin=47,rightMargin=47,topMargin=55,bottomMargin=48,title='多资产配置风险管理项目问答原文记录',author='用户与助手的项目对话',pageCompression=1)
        self.addPageTemplates(PageTemplate(id='main',frames=[Frame(47,48,CONTENT,H-103,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=self.decorate))
    def decorate(self,c,d):
        c.setFont('Body',8);c.setFillColor(MUTED)
        c.drawString(47,H-30,'多资产配置风险管理 · 问答原文记录')
        c.drawRightString(W-47,H-30,MANIFEST['first'][:10].replace('-','.')+'—'+MANIFEST['last'][:10].replace('-','.'))
        c.setStrokeColor(LINE);c.line(47,H-39,W-47,H-39);c.line(47,37,W-47,37)
        c.drawString(47,23,'按原始顺序保留 · 历史对话')
        c.drawRightString(W-47,23,str(d.page))
    def afterFlowable(self,f):
        if hasattr(f,'bookmark_key'):
            self.canv.bookmarkPage(f.bookmark_key)
            self.canv.addOutlineEntry(f.bookmark_title,f.bookmark_key,level=f.bookmark_level,closed=True)
            if f.bookmark_level==0:self.notify('TOCEntry',(0,f.bookmark_title,self.page,f.bookmark_key));DAY_PAGES[f.bookmark_title]=self.page
        if hasattr(f,'message_number'):MESSAGE_PAGES[f.message_number]=self.page

def localdate(ts):return datetime.datetime.fromisoformat(ts.replace('Z','+00:00')).astimezone(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')

def make_story():
    story=[Spacer(1,105),para('多资产配置风险管理<br/>项目问答原文记录','title'),para(MANIFEST['first'][:10]+'—'+MANIFEST['last'][:10],'h'),Spacer(1,18)]
    scope=f'从原记录第 {MANIFEST.get("start_message",1)} 条开始，至第 {MANIFEST.get("end_message",2218)} 条结束。' if MANIFEST.get('start_message',1)>1 else '本册收录当前聊天及其分支创建前继承的原始对话。'
    story+=[para(scope+f'共 {len(MESSAGES):,} 条文字记录，约 {MANIFEST["characters"]/10000:.1f} 万字符。用户问题、完整回答和追问按原顺序保留。'),para('起始问题：项目用到了国债数据的哪些数据，哪些数据字段？详细说明一下，并举出直观的数据实例。此前的模型开发与回测对话不收录。' if MANIFEST.get('start_message',1)==2078 else '保留原始对话顺序。'),para('沿用原记录编号，便于核对。仅调整目录、时间标识与版式，不对所选范围的问答作摘要，也不将后续结论改写进早期回答。'),para('公式按原式排版，表格保留全部单元格，能够恢复的图片随原对话附入。代码和流程图源文保留。所选范围的原始 Markdown 与消息 JSON 同时作为 PDF 附件保存，便于复制公式和核对原文。'),para('不合并其他聊天的新内容。系统指令、内部推理、工具执行日志和界面控制事件不属于问答正文。时间统一显示为北京时间。'),Spacer(1,25),para('整理日期  2026 年 12 月 1 日','meta'),PageBreak(),para('日期目录','title')]
    toc=TableOfContents();toc.levelStyles=[ParagraphStyle('toc',fontName='Body',fontSize=10,leading=19,spaceBefore=5,leftIndent=0,rightIndent=25)];story.extend([toc,PageBreak(),para('用户问题索引','title'),para('索引展示问题开头并链接至原文。完整问题及所有回复均在正文保留。','meta')])
    for m in MESSAGES:
        if m['role']!='user':continue
        text=m['text'];label=text
        if '## My request:' in label:label=label.split('## My request:',1)[1]
        if '<send_user_message_question_reply>' in label:
            try:
                a=json.loads(re.sub(r'</?send_user_message_question_reply>','',label).strip());label=' / '.join(x.get('question','')+' '+x.get('answer','') for x in a)
            except Exception:pass
        label=re.sub(r'\s+',' ',label).strip();label=label[:100]+('…' if len(label)>100 else '')
        story.append(para(f'<link href="#m{m["number"]}" color="#216388">{m["number"]:04d}　{safe_text(label)}</link>','meta'))
    prev=None
    for m in MESSAGES:
        date=localdate(m['timestamp']);day=date[:10]
        if day!=prev:
            story.append(PageBreak());p=para(day,'day');p.bookmark_key='d'+day;p.bookmark_title=day;p.bookmark_level=0;story.append(p);prev=day
        kind='用户' if m['role']=='user' else ('助手 · 完整回答' if m['phase']=='final_answer' else '助手 · 提问' if m['phase']=='question_card' else '助手 · 过程回复')
        p=para(f'{m["number"]:04d}　{kind}　<span>{date[11:]}</span>'.replace('<span>','').replace('</span>',''),'message');p.message_number=m['number']
        if m['role']=='user':p.bookmark_key='m'+str(m['number']);p.bookmark_title=f'{m["number"]:04d} '+re.sub(r'\s+',' ',m['text'])[:65];p.bookmark_level=1
        story.append(p);story.extend(body(m['text']))
        for path in m['images']:story.extend(add_image(path))
        # File attachment paths are not always emitted as an image block.
        if not m['images']:
            for path in dict.fromkeys(re.findall(r'(?:path=")([^"]+\.(?:png|jpg|jpeg))',m['text'],re.I)):story.extend(add_image(path))
    return story

if __name__=='__main__':
    path=OUT/'排版中.pdf';doc=ArchiveDoc(path);story=make_story();print('flowables',len(story),flush=True);doc.multiBuild(story,maxPasses=4)
    from pypdf import PdfReader,PdfWriter
    reader=PdfReader(path);writer=PdfWriter();writer.clone_document_from_reader(reader)
    writer.add_attachment('问答原文.md',(OUT/'问答原文.md').read_bytes());writer.add_attachment('messages.json',(OUT/'messages.json').read_bytes())
    writer.add_metadata({'/Title':'多资产配置风险管理项目问答原文记录','/Author':'项目对话记录','/Subject':'完整历史问答，不作摘要'})
    final=ROOT/'artifacts/deliverables/多资产配置风险管理项目_完整问答记录.pdf'
    with final.open('wb') as f:writer.write(f)
    audit=dict(pages=len(reader.pages),messages=len(MESSAGES),message_markers=len(MESSAGE_PAGES),day_pages=DAY_PAGES,message_pages=MESSAGE_PAGES,math_occurrences=MATH_USED,images_embedded=len(IMAGES_USED),missing_images=sorted(set(MISSING_IMAGES)),pdf=str(final),pdf_bytes=final.stat().st_size,pdf_sha256=hashlib.sha256(final.read_bytes()).hexdigest())
    (OUT/'pdf-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in audit.items() if k not in ['message_pages','day_pages']},ensure_ascii=False,indent=2))
