# Hình trang trí chủ đề âm nhạc + đường đua: đồ vật chung, tự vẽ. Đơn vị: bán kính khoảng 1
from cast import Art,ink,lite,curve,plane,ic_heart,ic_star,MM,textw
import math
def spark(a,x,y,k):   # sao lấp lánh 4 cánh
    p=[]
    for i in range(8): r=k if i%2==0 else k*.26; t=math.pi*i/4; p.append((x+r*math.sin(t),y-r*math.cos(t)))
    a.poly(p)
def note(a,x,y,k,two=False):
    with a.at(x,y,k):
        a.disc(-.3,.55,.34,.25,-20); a.line([(0,.5),(0,-.65)],.15)
        if two: a.disc(.65,.38,.34,.25,-20); a.line([(.95,.33),(.95,-.85)],.15); a.poly([(-.07,-.72),(1.02,-.95),(1.02,-.6),(-.07,-.37)])
        else: a.poly(curve((0,-.72),(.2,-.4),(.55,-.15),(.5,.2),(.38,-.02),(0,-.25)))
def blade(P,w):       # lá: dải cong Bezier bậc 2, thon dần về ngọn
    L=[];R=[]; (x0,y0),(x1,y1),(x2,y2)=P
    for i in range(25):
        t=i/24; x=(1-t)**2*x0+2*t*(1-t)*x1+t*t*x2; y=(1-t)**2*y0+2*t*(1-t)*y1+t*t*y2
        dx=2*(1-t)*(x1-x0)+2*t*(x2-x1); dy=2*(1-t)*(y1-y0)+2*t*(y2-y1); n=math.hypot(dx,dy); h=w*(1-t**3)*(.75+.5*t*(1-t)*2)+.02
        L.append((x-dy/n*h,y+dx/n*h)); R.append((x+dy/n*h,y-dx/n*h))
    return L+R[::-1]
def leek(a):          # hành: thân trắng thon dài, hai lá dẹt tẽ chữ Y, lá để rỗng có gân cho khác màu thân
    with a.at(.12,-.1,1,36):
        ink(a,lambda t:(t.poly(curve((-.13,.3),(-.17,-.1),(-.42,-.52),(-.8,-.86),(-.58,-1.14),(-.2,-.82),(.02,-.4),(.13,.0),(.13,.3))),
                        t.poly(curve((-.06,.2),(0,-.4),(.08,-.9),(.1,-1.42),(.47,-1.42),(.42,-.8),(.26,-.25),(.13,.2)))),.17)
        a.line([(-.03,-.1),(-.26,-.52),(-.56,-.86)],.05); a.line([(.1,-.2),(.22,-.7),(.28,-1.2)],.05)
        lite(a,lambda t:t.poly(curve((-.15,.26),(0,.34),(.15,.26),(.15,.9),(.2,1.45),(.1,1.68),(-.1,1.68),(-.2,1.45),(-.15,.9))),.12)
        for x in(-.1,0,.1): a.line([(x,1.68),(x*1.8,1.86)],.055)
def bread(a):         # baguette
    with a.at(0,0,1,-38):
        lite(a,lambda t:t.poly(curve((-1.35,0),(-1.05,-.33),(0,-.42),(1.05,-.33),(1.35,0),(1.05,.33),(0,.42),(-1.05,.33))),.08)
        for x in(-.8,-.27,.27,.8): a.line([(x-.13,.2),(x+.13,-.22)],.12,True)
    for x,y in((-.62,-.5),(-.2,-.82)): a.arc(x,y,.13,90,270,.075); a.arc(x,y-.26,.13,-90,90,.075)   # hơi nóng
def cup(a):           # cúp vô địch có ngôi sao
    for k in(-1,1): a.arc(k*.6,-.45,.36,-90*k-90 if k<0 else -100,90 if k>0 else -280,.15)
    lite(a,lambda t:t.poly([(-.68,-.95),(.68,-.95),(.62,-.3),(.4,.12),(.14,.32),(-.14,.32),(-.4,.12),(-.62,-.3)]),.08)
    a.rrect(-.8,-1.08,.8,-.9,.08); a.line([(0,.3),(0,.68)],.2); a.rrect(-.36,.6,.36,.78,.07); a.rrect(-.6,.84,.6,1.12,.08)
    with a.at(0,-.4,.36): ic_star(a,True)
def carrot(a):        # cà rốt
    with a.at(0,0,1,38):
        for x,an in((-.3,-28),(.3,28),(0,0)): lite(a,lambda t:t.disc(x,-.95,.15,.42,an),.07)
        lite(a,lambda t:t.poly(curve((0,-.62),(.44,-.5),(.4,0),(.16,.75),(0,1.25),(-.16,.75),(-.4,0),(-.44,-.5))),.08)
        for x0,x1,y in((-.4,-.12,-.2),(.38,.1,.05),(-.27,-.05,.35),(.2,.04,.6)): a.line([(x0,y),(x1,y+.03)],.075,True)
def sticker(a,x,y,r,fn,k=.62):   # nhãn dán tròn viền răng cưa mềm
    n=22; a.poly([((x+(r+.13*math.cos(n*t))*math.cos(t)),(y+(r+.13*math.cos(n*t))*math.sin(t))) for t in [2*math.pi*i/330 for i in range(330)]])
    a.disc(x,y,r-.32,sub=True,n=80)
    with a.at(x,y,r*k): fn(a)
def equal(a,x0,x1,y,h,p=1.0,cell=.62):   # equalizer: cột ô vuông bo góc, dáng do hai sóng cộng lại
    n=int((x1-x0)/p)
    for i in range(n):
        u=i/(n-1); v=math.sin(math.pi*u)**.6*(.42+.33*math.sin(u*17+.6)+.25*math.sin(u*41)); m=max(1,round(v*h/cell))
        for j in range(m): a.rrect(x0+i*p,y-j*cell-cell*.72,x0+i*p+p*.72,y-j*cell,.12)
def scene(a):
    """khung 42 x 25 mm, gốc ở giữa"""
    for i,f in enumerate((leek,bread,cup,carrot)): sticker(a,(i-1.5)*10.4,-5.6,4.3,f,(.5,.6,.66,.62)[i])
    for x,y in((-10.4,-9.6),(0,-1.4),(10.4,-9.6)): spark(a,x,y,.75)
    equal(a,-20.4,20.4,8.2,6.6)
    for dy in(8.75,9.35): a.line([(-20.3,dy),(20.1,dy)],.2)     # vạch đường đua
    note(a,-17.3,3.1,1.15,True); note(a,17.6,3.0,1.15); note(a,-2.2,1.6,.85); note(a,8.4,1.3,.85,True)
