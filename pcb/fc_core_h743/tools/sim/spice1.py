from ng import *
# 1. OR-ing LM66100: Ron 79 mOhm, diode thân ~0,5 V ở 10 mA, ngưỡng ON -150 mV, OFF +35 mV (điển hình, datasheet)
SW='''.model lm sw(ron=0.079 roff=5meg vt=0.0575 vh=0.0925)
.model bd d(is=4e-11 n=1 rs=0.12)
'''
def oring(v1,v2,fix):   # v1=USB, v2=POWER. Công tắc đóng khi VIN-CE > 150 mV, mở khi < -35 mV
    st='''Rpu vb ce4 47k
Sst ce4 0 pm vb stm
.model stm sw(ron=50 roff=100meg vt=-0.0575 vh=0.0925)''' if fix else 'Rce ce4 vb 1'
    o=run('''or
V1 vs1 0 PWL(0 0 100u %g)
V2 vs2 0 PWL(0 0 150u %g)
R1 vs1 vb 0.15
R2 vs2 pm 0.05
C1 vb 0 4.7u
C2 pm 0 4.7u
Rb vb 0 55k
Rp pm 0 10k
S3 vb out vb pm lm
D3 vb out bd
S4 pm out pm ce4 lm
D4 pm out bd
Cce ce4 0 10p
Co out 0 30u
Il out 0 PWL(0 0 1m 0 1.1m 1.2)
%s
%s.tran 1u 4m'''%(v1,v2,st,SW))
    k=o['time']>3e-3; i1=((o['vs1']-o['vb'])/.15)[k].mean(); i2=((o['vs2']-o['pm'])/.05)[k].mean(); return o['out'][k].mean(),i1,i2
print('OR-ing, tai 1.2 A | USB / POWER -> +5V, dong USB, dong POWER')
for v1,v2 in((5,0),(0,5),(5.0,5.0),(5.1,5.05),(5.0,5.1),(5.0,5.3),(5.3,5.0)):
    a,b=oring(v1,v2,0),oring(v1,v2,1); print('  %.2f/%.2f  cu: %.2f V  %.2f A %.2f A | sua: %.2f V  %.2f A %.2f A'%(v1,v2,*a,*b))
# 2. cắm nóng: nguồn 5,0-5,3 V qua dây có điện cảm, tụ gốm 4,7 uF giảm còn ~2,5 uF ở 5 V, TVS SMF5.0A (VBR 6,4-7 V)
def plug(v,l,r,extra=''):
    o=run('''plug
V1 a 0 %g
S1 a b c 0 s
.model s sw(ron=0.01 roff=10meg vt=0.5 vh=0)
Vc c 0 PULSE(0 1 5u 10n 10n 1 2)
L1 b d %g
R1 d x %g
C1 x y 2.5u
Re y 0 0.005
DZ 0 x tvs
.model tvs d(bv=6.7 ibv=1m rs=0.02 is=1e-12)
RL x 0 100
%s
.tran 5n 150u'''%(v,l,r,extra)); return o['x'].max()
print('Cam nong (dinh V; tran LM66100 = 6 V):')
for n,v,l,r in(('USB 1 m, F1 0.12 ohm',5.1,.6e-6,.30),('POWER day 20 cm',5.2,.25e-6,.05),('POWER day 20 cm 5.3 V',5.3,.25e-6,.05)):
    print('  %-24s nay %.2f V | them 1 ohm+22uF (con 12uF) %.2f V | them 0.5 ohm+22uF %.2f'%(n,plug(v,l,r),plug(v,l,r,'Rs x s 1\nCs s 0 12u'),plug(v,l,r,'Rs x s 0.5\nCs s 0 12u')))
