"""Export only user-visible messages from this chat's exact fork ancestry."""
from pathlib import Path
import json, re, hashlib, collections, base64, argparse

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/deliverables/项目问答原文记录_20261201'
OUT.mkdir(parents=True,exist_ok=True)
HOME=Path('C:/Users/jwf19/.codex')
CURRENT='01a21853-6956-7af3-9390-589c764ecc95'
CUTOFF='2026-12-01T14:39:23.570Z'
SOURCES=[]; MESSAGES=[]; SKIPPED=collections.Counter()

def locate(tid):
    for d in ['sessions','archived_sessions']:
        for p in (HOME/d).rglob('*'+tid+'.jsonl'): return p
    raise FileNotFoundError(tid)

def ingest(tid,limit=None):
    p=locate(tid)
    with p.open('rb') as f:
        first=f.readline(); meta=json.loads(first)['payload']
    h=meta.get('history_base')
    if h: ingest(h['thread_id'],h['end_byte_offset'])
    n=0; digest=hashlib.sha256()
    with p.open('rb') as f:
        while limit is None or f.tell()<limit:
            offset=f.tell(); line=f.readline()
            if not line: break
            digest.update(line); x=json.loads(line); q=x.get('payload',{})
            if x.get('timestamp','')>=CUTOFF and tid==CURRENT: break
            if x['type']=='response_item' and q.get('type')=='message' and q.get('role') in ['user','assistant']:
                if q.get('channel') in ['analysis','summary']: continue
                content=q.get('content',[])
                text='\n'.join(a.get('text','') for a in content if a.get('type') in ['input_text','output_text','text'])
                if q['role']=='user' and (text.startswith('# AGENTS.md instructions') or text.startswith('<environment_context>') or text.startswith('<permissions instructions>') or text.startswith('<external_codex_apps_open_page>')):
                    SKIPPED['injected_context']+=1; continue
                imgs=[]
                for a in content:
                    if a.get('type') in ['input_image','image']:
                        url=a.get('image_url',a.get('url',''))
                        if isinstance(url,dict):url=url.get('url','')
                        if url.startswith('data:image/'):
                            raw=base64.b64decode(url.split(',',1)[1]); ext='png' if 'png' in url[:30] else 'jpg'
                            imagepath=OUT/'images'/f'{hashlib.sha256(raw).hexdigest()[:24]}.{ext}'
                            imagepath.parent.mkdir(exist_ok=True);imagepath.write_bytes(raw);imgs.append(str(imagepath))
                if not text and not imgs:continue
                MESSAGES.append(dict(role=q['role'],phase=q.get('phase',q.get('channel','')),timestamp=x.get('timestamp'),text=text,images=imgs,source_thread=tid,source_byte=offset))
                n+=1
            elif x['type']=='response_item' and q.get('type') in ['function_call','custom_tool_call'] and 'request_user_input' in q.get('name',''):
                raw=q.get('arguments',q.get('input',''))
                try:
                    a=json.loads(raw) if isinstance(raw,str) else raw
                    if a.get('questions'):
                        MESSAGES.append(dict(role='assistant',phase='question_card',timestamp=x.get('timestamp'),text=json.dumps(a['questions'],ensure_ascii=False,indent=2),images=[],source_thread=tid,source_byte=offset))
                except Exception: pass
    SOURCES.append(dict(thread=tid,path=str(p),read_limit=limit,messages=n,sha256_of_read_prefix=digest.hexdigest()))

ingest(CURRENT)
for i,m in enumerate(MESSAGES,1):m['number']=i;m['text_sha256']=hashlib.sha256(m['text'].encode()).hexdigest()
parser=argparse.ArgumentParser()
parser.add_argument('--start-message',type=int,default=1)
args=parser.parse_args()
MESSAGES=[m for m in MESSAGES if m['number']>=args.start_message]
(OUT/'messages.json').write_text(json.dumps(MESSAGES,ensure_ascii=False,indent=2),encoding='utf8')
manifest=dict(sources=SOURCES,cutoff=CUTOFF,start_message=args.start_message,end_message=MESSAGES[-1]['number'],messages=len(MESSAGES),characters=sum(len(m['text']) for m in MESSAGES),roles=dict(collections.Counter(m['role'] for m in MESSAGES)),skipped=dict(SKIPPED),first=MESSAGES[0]['timestamp'],last=MESSAGES[-1]['timestamp'])
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
md=['# 多资产配置风险管理项目问答原文记录\n']
for m in MESSAGES:
    md.append(f"\n## {m['number']:04d} {'用户' if m['role']=='user' else '助手'} · {m['timestamp']} · {m['phase']}\n\n"+m['text']+'\n')
    for p in m['images']:md.append(f'\n![原始附件]({p})\n')
(OUT/'问答原文.md').write_text(''.join(md),encoding='utf8')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
