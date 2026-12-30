import sys,re,collections
for n in sys.argv[1:]:
 t=open(n+'/drc.rpt').read()
 print(n,re.findall(r'^\*\* Found .*',t,re.M))
 issues=re.split(r'\n(?=\[)',t)
 print(collections.Counter(q[1:].split(']')[0] for q in issues[1:]))
 for q in issues[1:]:
    if 'error' in q and not q.startswith(('[unconnected','[solder_mask')):print(q[1:].split(']')[0],*re.findall(r'\): (.*)',q)[:2])
