import re,copy
class Q(str): pass   # quoted string
def parse(s):
    st=[[]]
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()"]+)',s):
        if m.group(2)=='(': st.append([])
        elif m.group(2)==')': a=st.pop(); st[-1].append(a)
        elif m.group(3) is not None: st[-1].append(m.group(3))
        else: st[-1].append(Q(m.group(1)))
    return st[0][0]
def dump(x,ind=0):
    if isinstance(x,list):
        if all(not isinstance(i,list) for i in x): return '('+' '.join(dump(i) for i in x)+')'
        o='('; first=True
        for i in x:
            if isinstance(i,list): o+='\n'+'\t'*(ind+1)+dump(i,ind+1)
            else: o+=('' if first else ' ')+dump(i)
            first=False
        return o+'\n'+'\t'*ind+')'
    return '"%s"'%x if isinstance(x,Q) else str(x)
def kids(l,k): return [i for i in l if isinstance(i,list) and i and i[0]==k]
D='/usr/share/kicad/symbols/'
_c={}
def lib(n):
    if n not in _c: _c[n]={s[1]:s for s in kids(parse(open(D+n+'.kicad_sym').read()),'symbol')}
    return _c[n]
def sym(l,n):
    s=copy.deepcopy(lib(l)[n]); e=kids(s,'extends')
    if e:
        b=sym(l,e[0][1]); base=b[1].split(':')[-1]
        props={p[1]:p for p in kids(s,'property')}
        b=[i for i in b if not(isinstance(i,list) and i[0]=='property' and i[1] in props)]
        b[2:2]=list(props.values())
        for u in kids(b,'symbol'): u[1]=Q(u[1].replace(base,n,1))
        s=b
    s[1]=Q(l+':'+n); return s
def pins(s):
    r={}
    for u in kids(s,'symbol'):
        for p in kids(u,'pin'):
            at=kids(p,'at')[0]; r.setdefault(str(kids(p,'number')[0][1]),(float(at[1]),float(at[2]),int(float(at[3])),str(kids(p,'name')[0][1]),str(p[1])))
    return r
