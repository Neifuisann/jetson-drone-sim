src=open('spice1.py').read(); exec(src[src.index('from ng'):src.index('# 1.')]); exec(src[src.index('def plug'):src.index("print('Cam nong")])
def P2(v,l,r,cd,extra): 
    global run; r0=run; run=lambda t:r0(t.replace('C1 x y 2.5u','C1 x y %g'%cd)); o=plug(v,l,r,extra); run=r0; return o
print('POWER 5,3 V; day 20 / 40 / 80 cm:')
for n,c,r in(('22uF gom (18u) + 0.33',18e-6,.33),('2x22uF gom (36u) + 0.33',36e-6,.33),('22uF gom (18u) + 0.47',18e-6,.47),('tantal 47uF ESR 0.5',47e-6,.5),('tantal 47uF ESR 1',47e-6,1.),('tantal 100uF ESR 0.4',1e-4,.4)): print('  %-26s'%n,['%.2f'%P2(5.3,l,.05,2.5e-6,'Rs x s %g\nCs s 0 %g'%(r,c)) for l in(.25e-6,.5e-6,1e-6)],'| C2 = 1uF:',['%.2f'%P2(5.3,l,.05,.8e-6,'Rs x s %g\nCs s 0 %g'%(r,c)) for l in(.25e-6,.5e-6,1e-6)])
print('USB 5,25 V; day 1 / 2 m:')
for n,cd,c,r in(('C1 4.7uF nhu cu',2.5e-6,1e-12,1),('C1=1uF, 1 ohm+10uF',.8e-6,5e-6,1),('C1=1uF, 1.5 ohm+10uF',.8e-6,5e-6,1.5),('C1=4.7uF, 1 ohm+10uF',2.5e-6,5e-6,1)): print('  %-26s'%n,['%.2f'%P2(5.25,l,.3,cd,'Rs x s %g\nCs s 0 %g'%(r,c)) for l in(.6e-6,1.2e-6)])
