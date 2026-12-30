import sys,re
def parse(s):
    t=re.findall(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()]+',s); st=[[]]
    for x in t:
        if x=='(': st.append([])
        elif x==')': a=st.pop(); st[-1].append(a)
        else: st[-1].append(x.strip('"'))
    return st[0][0]
n=parse(open(sys.argv[1]).read())
g=lambda l,k:[x for x in l if isinstance(x,list) and x and x[0]==k]
comps={}
for c in g(g(n,'components')[0],'comp'):
    r=g(c,'ref')[0][1]; comps[r]=(g(c,'value')[0][1],(g(c,'footprint') or [[0,'']])[0][1].split(':')[-1],{f[1][1] if isinstance(f[1],list) else '':(f[2] if len(f)>2 else '') for f in g((g(c,'fields') or [[]])[0],'field')}.get('LCSC',''), g(c,'sheetpath')[0][1][1] if g(c,'sheetpath') else '')
nets={}
for x in g(g(n,'nets')[0],'net'):
    nets[g(x,'name')[0][1]]=[(g(y,'ref')[0][1],g(y,'pin')[0][1],(g(y,'pinfunction') or [[0,'']])[0][1]) for y in g(x,'node')]
