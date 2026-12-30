import re,sys
def parse(s):
    st=[[]]
    for q,a in re.findall(r'"((?:\\.|[^"\\])*)"|([()]|[^\s()"]+)',s):
        if a=='(' : st.append([])
        elif a==')': x=st.pop(); st[-1].append(x)
        else: st[-1].append(a or q)
    return st[0][0]
R=parse(open('/tmp/claude-1000/s/685193980933/scratchpad/q/strict/n.net').read()); g=lambda t,n:[k for k in t if isinstance(k,list) and k and k[0]==n]
V={g(c,'ref')[0][1]:(g(c,'value')[0][1],g(c,'footprint')[0][1].split(':')[1]) for c in g(g(R,'components')[0],'comp')}; D={}
for n in g(g(R,'nets')[0],'net'):
    nm=g(n,'name')[0][1]
    for d in g(n,'node'): D.setdefault(g(d,'ref')[0][1],{})[g(d,'pin')[0][1]]=((g(d,'pinfunction') or [['','']])[0][1],nm)
kk=lambda r:(re.match(r'\D+',r)[0],int(re.search(r'\d+',r)[0]))
if __name__=='__main__':
    key=lambda k:(0,int(k)) if k.isdigit() else (1,k); sh=lambda n:'NC' if n.startswith('unconnected') else n
    for r in sorted(D,key=kk):
        if r[0] in 'UJDYLFQS' or r[:2] in('FB','RN'): print(r,*V[r],'|',' '.join('%s:%s=%s'%(p,D[r][p][0],sh(D[r][p][1])) for p in sorted(D[r],key=key)))
    print('--- R/C'); print(' ; '.join(r+' '+V[r][0]+' '+'~'.join(D[r][p][1] for p in sorted(D[r])) for r in sorted(D,key=kk) if re.match(r'[RC]\d',r)))
