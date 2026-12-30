# họa tiết tam giác hướng bay: khung 5,5 x 5,5 mm như cũ, mũi nhọn chỉ +X
import math
from art import *
from motif import spark
def rtri(a,x0,x1,h,r=.16,sub=False):     # tam giác bo góc nhẹ: đáy x0, mũi x1, cao h
    A=[(x0,-h/2),(x1,0),(x0,h/2)]; o=[]; R=(.22,.10,.22)
    for i in range(3):
        p,q,s=A[i-1],A[i],A[(i+1)%3]; u=lambda m:(lambda d:((m[0]-q[0])/d,(m[1]-q[1])/d))(math.hypot(m[0]-q[0],m[1]-q[1])); a1,b1=u(p),u(s); k=R[i]*2
        P,Q=(q[0]+a1[0]*k,q[1]+a1[1]*k),(q[0]+b1[0]*k,q[1]+b1[1]*k)
        o+=[((1-t)**2*P[0]+2*t*(1-t)*q[0]+t*t*Q[0],(1-t)**2*P[1]+2*t*(1-t)*q[1]+t*t*Q[1]) for t in[j/8 for j in range(9)]]
    a.poly(o,sub)
def off(x0,x1,h,d):     # thu tam giác vào trong một khoảng d đều ba cạnh
    L=x1-x0; al=math.atan2(h/2,L); nx0=x0+d; nx1=x1-d/math.sin(al); return nx0,nx1,(nx1-nx0)*2*math.tan(al)
X0,X1,H=-2.53,2.97,5.5
half=lambda x,h=H,x0=X0,x1=X1:(x1-x)/(x1-x0)*h/2
def A(a):   # viền đôi, lõi đặc, sao khoét, ba vạch gió ở đuôi
    rtri(a,X0,X1,H); rtri(a,*off(X0,X1,H,.24),sub=True); q=off(X0,X1,H,.48); rtri(a,*q)
    s=Art(); s.M=list(a.M); spark(s,-.35,0,1.05); a.p.BooleanSubtract(s.p)
def cells(a,x,w,h,cell=.42,g=.17,r=.1):       # một cột equalizer, đối xứng qua trục
    n=int((h*2+g)/(cell+g)); T=n*cell+(n-1)*g; c=(h*2-(n-1)*g)/n
    for i in range(n): y=-h+i*(c+g); a.rrect(x,y,x+w,y+c,r)
def B(a):   # đuôi là các cột equalizer cao dần theo tam giác, đầu là mũi đặc có ngôi sao
    x=X0
    for w in(.40,.46,.54): cells(a,x,w,half(x+w/2)-.02); x+=w+.17
    q=(x,X1,2*half(x)); rtri(a,*q); s=Art(); s.M=list(a.M); spark(s,x+1.12,0,.82); a.p.BooleanSubtract(s.p)
def C(a):   # khối đặc, đuôi khoét ô equalizer nhảy nhịp, sao ở giữa
    rtri(a,X0,X1,H); L=(2,4,3,5,4,2,1) if 0 else (1,3,2,4,2,3,1); 
    for i,n in enumerate(L):
        y=(i-3)*.60
        for k in range(n): a.rrect(X0+.28+k*.46,y-.19,X0+.28+k*.46+.29,y+.19,.08,True)
def D(a):   # viền ngoài + lõi: ba nấc chữ V như vạch tăng tốc, mũi đặc có sao
    rtri(a,X0,X1,H)
    for d,w in((.62,.2),(1.18,.2)):          # khe chữ V song song hai cạnh, hở ở đuôi
        al=math.atan2(H/2,X1-X0); n=d/math.cos(al); f=lambda x:half(x)-n
        xe=X0+(half(X0)-n)/math.tan(al); a.line([(X0-.3,-f(X0-.3)),(xe,0),(X0-.3,f(X0-.3))],w,True)
    s=Art(); s.M=list(a.M)
def E(a):   # viền đôi + equalizer trong lõi
    rtri(a,X0,X1,H); rtri(a,*off(X0,X1,H,.22),sub=True); q=off(X0,X1,H,.44); x=q[0]; h=lambda x:half(x,q[2],q[0],q[1])
    for w in(.40,.46): cells(a,x,w,h(x+w/2)-.02,.44,.21); x+=w+.21
    rtri(a,x,q[1],2*h(x)); s=Art(); s.M=list(a.M); spark(s,x+.84,0,.64); a.p.BooleanSubtract(s.p)
MAU=dict(A=A,B=B,C=C,D=D,E=E)
