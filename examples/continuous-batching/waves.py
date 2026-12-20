"""Private engine smoke test. Inspect engine counters separately for packed steps."""
import sys,time,threading,secrets,json,requests
from concurrent.futures import ThreadPoolExecutor
from replay import base,model

def wave(n):
    names=['violet','jade','cobalt','ruby'][:n]
    start=threading.Barrier(n)
    def client(name):
        prompt=f'Project name: {name}. Write a 1500-word textbook chapter on Queue Scheduling. Start with a heading containing the project name and Queue Scheduling. Continue directly into worked examples.'
        start.wait(10);t=time.monotonic();first=None;answer='';usage=None
        with requests.post(base+'v1/chat/completions',headers={'X-XE-Session':secrets.token_hex(32)},json=dict(model=model,temperature=0,max_tokens=256,messages=[dict(role='user',content=prompt)],stream=True,stream_options={'include_usage':True}),stream=True,timeout=(3,120)) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if not line.startswith(b'data:') or b'[DONE]' in line:continue
                event=json.loads(line[5:]);usage=event.get('usage') or usage
                for choice in event.get('choices',[]):
                    answer+=choice.get('delta',{}).get('content') or ''
                    if first is None and answer:first=time.monotonic()
        ok=bool(usage and usage['completion_tokens']==256 and name in answer[:150].lower() and 'queue' in answer[:200].lower() and not any(s in answer[:150].lower() for s in names if s!=name))
        return dict(name=name,ok=ok,first=first,end=time.monotonic(),ttft=first-t if first else None,usage=usage)
    with ThreadPoolExecutor(n) as pool:rows=list(pool.map(client,names))
    overlap=min(r['end'] for r in rows)-max(r['first'] for r in rows) if all(r['first'] for r in rows) else None
    print(json.dumps(dict(width=n,overlap=overlap,clients=rows)),flush=True)
    if not all(r['ok'] for r in rows) or not overlap or overlap<=0:raise RuntimeError('check completion, heading and visible overlap')
if __name__=='__main__':
    if sys.argv[1:]!=['--isolated']:sys.exit('Requires --isolated; only run on a private test engine')
    for width in (2,4,2):wave(width)
