"""Run ONLY on an isolated, idle B10 lab endpoint. One client; no proxy."""
import requests, secrets, time, json, re, sys
from cases import archive,valid
base='http://127.0.0.1:18175/'
model='mistral-nano-95b'
def count(s):
 r=requests.post(base+'tokenize',json=dict(model=model,messages=[dict(role='user',content=s)],max_tokens=1),timeout=30);r.raise_for_status();return r.json()['count']
def hits():
 r=requests.get(base+'metrics',timeout=5);r.raise_for_status();return float(re.search(r'^xe_serve_cached_tokens_total ([0-9.eE+-]+)',r.text,re.M)[1])
def ask(key,ms,expected,hit):
 before=hits();start=time.monotonic();text='';ttft=None;usage=None
 with requests.post(base+'v1/chat/completions',headers={'X-XE-Session':key},json=dict(model=model,messages=ms,max_tokens=48,temperature=0,stream=True,stream_options={'include_usage':True}),stream=True,timeout=(3,515)) as r:
  r.raise_for_status()
  for line in r.iter_lines(chunk_size=1):
   if not line.startswith(b'data:') or b'[DONE]' in line:continue
   item=json.loads(line[5:]);usage=item.get('usage') or usage
   for x in item.get('choices',[]):
    text+=x.get('delta',{}).get('content') or ''
    if text and ttft is None:ttft=time.monotonic()-start
 reused=hits()-before
 print(json.dumps(dict(usage=usage,ttft=ttft,reused=reused,correct=valid(expected,text))))
 if not usage or not valid(expected,text) or not (reused>=hit if hit else reused==0):raise RuntimeError('quality or reuse failed')
 return text,usage['prompt_tokens']
if __name__=='__main__':
 if sys.argv[1:] not in (['--isolated'],['--isolated','--long']):sys.exit('Use --isolated [--long] only on an idle private lab engine')
 for w in ([32768,65536,131072] if '--long' in sys.argv else [4096]):
  key=secrets.token_hex(32);s,expected=archive(w,count);ms=[dict(role='user',content=s)]
  first,n=ask(key,ms,'ready',0)
  if n!=w-512:raise ValueError(n)
  ms.extend([dict(role='assistant',content=first),dict(role='user',content='Return the three CHECKPOINT values in order 1 2 3, separated by spaces. Only the three words.')])
  _,a=ask(key,ms,expected,n);_,b=ask(secrets.token_hex(32),ms,expected,0)
  if a!=b:raise ValueError('different token counts')