# Bút vẽ cho lớp in lụa: mọi hình là đa giác, đầu nét luôn tròn
import math,pcbnew
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
import subprocess
FONT=FontProperties(fname=subprocess.run(['fc-match','-f','%{file}','URW Gothic:style=Book'],capture_output=True,text=True).stdout)
MM=1000000
class Art:
    def __init__(s): s.p=pcbnew.SHAPE_POLY_SET(); s.M=[(1,0,0,1,0,0)]
    # ma trận: đặt khung toạ độ con
    def at(s,x,y,k=1,a=0,mx=1):
        c,d=math.cos(math.radians(a)),math.sin(math.radians(a)); A=(k*mx*c,k*mx*d,-k*d,k*c,x,y); B=s.M[-1]
        s.M.append((B[0]*A[0]+B[2]*A[1],B[1]*A[0]+B[3]*A[1],B[0]*A[2]+B[2]*A[3],B[1]*A[2]+B[3]*A[3],B[0]*x+B[2]*y+B[4],B[1]*x+B[3]*y+B[5])); return s
    def __enter__(s): return s
    def __exit__(s,*a): s.M.pop()
    def _set(s,pts):
        m=s.M[-1]; q=pcbnew.SHAPE_POLY_SET(); q.NewOutline()
        for x,y in pts: q.Append(int((m[0]*x+m[2]*y+m[4])*MM),int((m[1]*x+m[3]*y+m[5])*MM))
        q.Simplify(); return q
    def poly(s,pts,sub=False):
        q=s._set(pts); (s.p.BooleanSubtract if sub else s.p.BooleanAdd)(q); return s
    def disc(s,x,y,r,ry=None,a=0,sub=False,n=40):
        ry=ry or r; c,d=math.cos(math.radians(a)),math.sin(math.radians(a))
        return s.poly([(x+r*math.cos(t)*c-ry*math.sin(t)*d,y+r*math.cos(t)*d+ry*math.sin(t)*c) for t in [2*math.pi*i/n for i in range(n)]],sub)
    def line(s,pts,w=.2,sub=False):
        for (x0,y0),(x1,y1) in zip(pts,pts[1:] or pts):
            a=math.atan2(y1-y0,x1-x0); r=w/2
            s.poly([(x1+r*math.cos(a+t),y1+r*math.sin(a+t)) for t in [-math.pi/2+math.pi*i/10 for i in range(11)]]+[(x0+r*math.cos(a+t),y0+r*math.sin(a+t)) for t in [math.pi/2+math.pi*i/10 for i in range(11)]],sub)
        return s
    def arc(s,x,y,r,a0,a1,w=.2,sub=False,ry=None):
        n=max(4,int(abs(a1-a0)/9)); ry=ry or r
        return s.line([(x+r*math.cos(math.radians(a0+(a1-a0)*i/n)),y+ry*math.sin(math.radians(a0+(a1-a0)*i/n))) for i in range(n+1)],w,sub)
    def rrect(s,x0,y0,x1,y1,r,sub=False):
        o=[]
        for cx,cy,a in((x1-r,y0+r,-90),(x1-r,y1-r,0),(x0+r,y1-r,90),(x0+r,y0+r,180)): o+=[(cx+r*math.cos(math.radians(a+t)),cy+r*math.sin(math.radians(a+t))) for t in range(0,91,10)]
        return s.poly(o,sub)
    def text(s,t,x,y,cap,sub=False,anchor='c',fat=.045,maxw=None,sq=.92):
        """chữ bo tròn: nét mảnh URW Gothic, phình ra `fat` mm với góc tròn. (x,y) = giữa chiều cao chữ hoa"""
        em=cap/.74; tp=TextPath((0,0),t,size=400,prop=FONT); V=[p*(em/400) for p in tp.to_polygons(closed_only=True)]
        xs=[q[0] for p in V for q in p]; x0,x1=min(xs),max(xs); w=(x1-x0)*sq
        if maxw and w>maxw-2*fat: sq*=(maxw-2*fat)/w; w=maxw-2*fat
        ox={'c':-w/2,'l':fat,'r':-w-fat}[anchor]; area=lambda p:sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(p,list(p[1:])+[p[0]]))/2
        big=max(V,key=lambda p:abs(area(p))); sg=1 if area(big)>0 else -1; q=pcbnew.SHAPE_POLY_SET()
        for want in(1,-1):
            for p in V:
                if (1 if area(p)>0 else -1)*sg!=want: continue
                g=s._set([(x+ox+(a[0]-x0)*sq,y+cap/2-a[1]) for a in p]); (q.BooleanAdd if want==1 else q.BooleanSubtract)(g)
        q.Inflate(int(fat*MM),pcbnew.CORNER_STRATEGY_ROUND_ALL_CORNERS,2000); (s.p.BooleanSubtract if sub else s.p.BooleanAdd)(q); s.w=w+2*fat; return s
def textw(t,cap,fat=.045,sq=.92):
    a=Art(); a.text(t,0,0,cap,fat=fat,sq=sq); return a.w
# ---- biểu tượng, vẽ trong ô tròn bán kính 1. Màu = phần được tô (sub=True để khoét)
def ic_bolt(a,s): a.poly([(.25,-.95),(-.62,.18),(-.05,.18),(-.25,.95),(.62,-.2),(.06,-.2)],s)
def ic_prop(a,s):
    for k in range(3): a.disc(.53*math.cos(math.radians(k*120-90)),.53*math.sin(math.radians(k*120-90)),.46,.23,k*120-65,s)
    a.disc(0,0,.2,sub=s)
def ic_pin(a,s):
    a.disc(0,-.28,.62,sub=s); a.poly([(-.56,-.02),(.56,-.02),(0,.95)],s); a.disc(0,-.28,.25,sub=not s)
def ic_wave(a,s):
    a.disc(-.62,.62,.2,sub=s); a.arc(-.62,.62,.68,-88,-2,.23,s); a.arc(-.62,.62,1.2,-86,-4,.23,s)
def ic_joy(a,s):
    a.disc(0,-.55,.36,sub=s); a.line([(0,-.4),(0,.3)],.24,s); a.rrect(-.8,.3,.8,.85,.25,s)
def ic_link(a,s):
    a.disc(-.55,.45,.34,sub=s); a.disc(.55,.45,.34,sub=s); a.disc(0,-.55,.34,sub=s); a.line([(-.55,.45),(0,-.55),(.55,.45)],.2,s)
def ic_can(a,s):   # CAN = lon nước có mặt cười
    a.rrect(-.6,-.85,.6,.85,.28,s); a.line([(-.35,-.5),(.35,-.5)],.16,not s); a.disc(-.24,-.05,.12,sub=not s); a.disc(.24,-.05,.12,sub=not s); a.arc(0,.12,.27,20,160,.14,not s)
def ic_chat(a,s):
    a.rrect(-.85,-.75,.85,.4,.35,s); a.poly([(-.45,.3),(.1,.3),(-.5,.9)],s)
    for x in(-.42,0,.42): a.disc(x,-.17,.13,sub=not s)
def ic_bug(a,s):
    a.disc(0,.2,.55,.66,sub=s); a.disc(0,-.55,.3,sub=s); a.line([(0,-.2),(0,.85)],.14,not s)
    for k in(-1,1):
        a.line([(k*.45,0),(k*.88,-.25)],.16,s); a.line([(k*.5,.3),(k*.93,.3)],.16,s); a.line([(k*.4,.6),(k*.82,.88)],.16,s); a.line([(k*.12,-.75),(k*.4,-.98)],.14,s); a.disc(k*.28,.2,.11,sub=not s)
def ic_plug(a,s):
    a.rrect(-.3,-.55,.6,.55,.2,s); a.line([(-.9,0),(-.2,0)],.24,s); a.line([(.55,-.27),(.9,-.27)],.2,s); a.line([(.55,.27),(.9,.27)],.2,s)
def ic_card(a,s):
    a.poly([(-.62,-.85),(.25,-.85),(.62,-.45),(.62,.85),(-.62,.85)],s)
    for x in(-.35,-.05,.25): a.line([(x,-.6),(x,-.38)],.14,not s)
    a.disc(-.22,.12,.1,sub=not s); a.disc(.22,.12,.1,sub=not s); a.arc(0,.25,.24,20,160,.13,not s)
def ic_cloud(a,s):
    a.disc(-.45,.15,.4,sub=s); a.disc(.05,-.2,.5,sub=s); a.disc(.52,.15,.36,sub=s); a.rrect(-.8,.1,.85,.55,.22,s)
def ic_compass(a,s):
    a.disc(0,0,.95,sub=s); a.disc(0,0,.74,sub=not s); a.poly([(0,-.6),(.2,0),(0,.6),(-.2,0)],s); a.disc(0,0,.1,sub=not s)
def ic_heart(a,s):
    a.disc(-.36,-.25,.42,sub=s); a.disc(.36,-.25,.42,sub=s); a.poly([(-.74,-.05),(.74,-.05),(0,.85)],s)
def ic_star(a,s): a.poly([((.95 if i%2==0 else .45)*math.sin(math.pi*i/5),-(.95 if i%2==0 else .45)*math.cos(math.pi*i/5)) for i in range(10)],s)
def ic_oops(a,s):
    a.disc(0,0,.85,sub=s); a.disc(-.3,-.18,.13,sub=not s); a.disc(.3,-.18,.13,sub=not s); a.arc(0,.58,.32,205,335,.16,not s)
def ic_loop(a,s): a.arc(0,0,.62,-40,230,.24,s); a.poly([(.2,-.85),(.95,-.55),(.3,-.02)],s)
def ic_boot(a,s): a.rrect(-.55,-.85,.1,.6,.15,s); a.rrect(-.55,.05,.85,.6,.28,s); a.line([(-.5,.82),(.75,.82)],.2,s)
def hexa(a,x,y,r,w=None):
    p=lambda r:[(x+r*math.cos(math.radians(60*i+30)),y+r*math.sin(math.radians(60*i+30))) for i in range(6)]
    a.poly(p(r)); w and a.poly(p(r-w),True)
def badge(a,x,y,t,icon,h=2.1,ang=0,cap=None,maxw=None):
    """nhãn cổng: viên thuốc trắng, chữ và biểu tượng khoét lỗ. Trả về bề dài"""
    cap=cap or h*.56; tw=textw(t,cap,.05); iw=h*.86 if icon else 0; L=h*.32+iw+h*.12*bool(icon)+tw+h*.42
    with a.at(x,y,1,ang):
        a.rrect(-L/2,-h/2,L/2,h/2,h*.42)
        if icon:
            with a.at(-L/2+h*.32+iw/2-h*.03,0,h*.40): icon(a,True)
        a.text(t,L/2-h*.42,0,cap,True,'r',.05)
    return L
