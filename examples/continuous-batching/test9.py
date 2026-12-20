from cases import archive,valid
for w in [32768,65536,131072]:
 s,answer=archive(w,lambda t:len(t.split()))
 assert len(s.split())==w-512 and len(set(answer.split()))==3
 assert all(abs(s.split().index(v)/len(s.split())-p)<.025 for v,p in zip(answer.split(),(.1,.5,.9)))
 assert valid(answer,answer) and not valid(answer,answer+' extra') and not valid(answer,' '.join(reversed(answer.split())))
print('fixture sizes, order, negative controls PASS')
