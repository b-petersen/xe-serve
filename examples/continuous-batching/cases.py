import secrets
def valid(expected,answer):return expected.split()==answer.strip().lower().split()
def archive(w,count):
 words=secrets.SystemRandom().sample('oak ruby lemon cobalt maple river plum violet peach jade mint tiger'.split(),3)
 def make(n,pad):
  lines=[f'Job {i}: queue {chr(65+i%20)}, cost {i*17%993}, pending.\n' for i in range(n)]
  for i,v in enumerate(words):lines[n*(1+4*i)//10]=f'CHECKPOINT {i+1} value: {v} .\n'
  return 'Archive with three CHECKPOINT values. Remember them for later.\n'+''.join(lines)+' blue'*pad+'\nEnd of archive. Reply only with READY.'
 target=w-512;n=1000
 for _ in range(7):
  l=count(make(n,0));n=max(10,int(n*(target-120)/l))
  if abs(l-target)<200 and l<=target:break
 pad=0
 for _ in range(6):
  text=make(n,pad);diff=target-count(text)
  if not diff:return text,' '.join(words)
  pad+=diff
  if pad<0:raise ValueError('overshoot')
 raise ValueError('size')
