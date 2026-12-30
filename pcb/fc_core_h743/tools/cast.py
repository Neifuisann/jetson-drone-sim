# Hàm tô nét dùng chung: ink, lite, curve, plane
from art import *
def _t(a,fn):
    t=Art(); t.M=list(a.M); fn(t); return t.p
def ink(a,fn,w=.2):    # mảng tối viền trắng (tóc, áo tối)
    p=_t(a,fn); q=pcbnew.SHAPE_POLY_SET(p); q.Inflate(int(w*MM),pcbnew.CORNER_STRATEGY_ROUND_ALL_CORNERS,2000); a.p.BooleanAdd(q); a.p.BooleanSubtract(p)
def lite(a,fn,w=.17):  # mảng trắng tách nền bằng khe tối
    p=_t(a,fn); q=pcbnew.SHAPE_POLY_SET(p); q.Inflate(int(w*MM),pcbnew.CORNER_STRATEGY_ROUND_ALL_CORNERS,2000); a.p.BooleanSubtract(q); a.p.BooleanAdd(p)
def curve(*P,n=14):    # đường cong mềm qua các điểm (Catmull-Rom, khép kín)
    o=[]; m=len(P)
    for i in range(m):
        a,b,c,d=P[i-1],P[i],P[(i+1)%m],P[(i+2)%m]
        for k in range(n):
            t=k/n; o.append(tuple(.5*(2*b[j]+(c[j]-a[j])*t+(2*a[j]-5*b[j]+4*c[j]-d[j])*t*t+(3*b[j]-a[j]-3*c[j]+d[j])*t**3) for j in(0,1)))
    return o
def plane(a):
    """máy bay giấy bay về +x, dài khoảng 2"""
    a.poly([(1.1,0),(-.95,-.85),(-.55,-.1)]); a.poly([(1.1,0),(-.55,.1),(-.7,.75),(-.18,.42),(.1,.62)])
