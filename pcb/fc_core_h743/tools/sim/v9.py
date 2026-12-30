import re
src=open('spice1.py').read(); exec(src[src.index('from ng'):src.index('# 1.')]); exec(src[src.index('def oring'):src.index("print('OR-ing")]); exec(src[src.index('def plug'):src.index("print('Cam nong")])
def P2(v,l,r,cd,extra,vbr):
    global run; r0=run; run=lambda t:r0(t.replace('C1 x y 2.5u','C1 x y %g'%cd).replace('bv=6.7','bv=%g'%vbr)); o=plug(v,l,r,extra); run=r0; return o
print('Cắm nóng, đỉnh áp ở chân LM66100 (trần 6 V)')
for vbr in(6.4,7.0):
    print('  VBR %.1f POWER 5,3 V dây 20/40/80 cm:'%vbr,['%.2f'%P2(5.3,l,.05,.8e-6,'Rs x s 0.33\nCs s 0 36u',vbr) for l in(.25e-6,.5e-6,1e-6)],' USB 5,25 V dây 1/2 m, PTC 0,06 ohm:',['%.2f'%P2(5.25,l,.24,.8e-6,'Rs x s 1\nCs s 0 5u',vbr) for l in(.6e-6,1.2e-6)])
print('Sụt áp cả chuỗi (nguồn -> +5V -> 5V ra cổng), V; CAN cần 4,5 V, buck/LDO cần 3,6 V')
def dc(v,rin,rsw,i33,iper,ptc,fb=.03):
    i5=i33*3.3/.9/5; I=i5+iper; p5=v-I*(rin+rsw); return p5,p5-iper*(ptc+fb+.05)
for n,v,rin in(('POWER 5,3 V, dây 0,05',5.3,.05),('POWER 5,0 V',5.0,.05),('USB 5,0 V + cáp 0,15 + PTC 0,21',5.0,.36),('USB 4,75 V + cáp 0,15 + PTC 0,21',4.75,.36)):
    for i33,ip in((.45,.2),(.45,.5),(.6,1.0)): a=dc(v,rin,.14,i33,ip,.21); print('  %-34s 3,3V %.2f A, ngoại vi %.1f A: +5V %.2f, ra cổng %.2f %s'%(n,i33,ip,*a,'' if a[1]>4.5 else '<- CAN dưới mức'))
exec(src[src.index("SW='''"):src.index('def oring')])
print('Chọn nguồn USB/POWER, tải 1,2 A:'); 
for v1,v2 in((5,0),(0,5),(5,5),(5.1,5.05),(5,5.3)): print('  %.2f/%.2f -> +5V %.2f V, USB %.2f A, POWER %.2f A'%(v1,v2,*oring(v1,v2,1)))
# đo pin: 4S đầy 16,8 V; và lọc
print('Đo pin ESC: 16,8 V ->%.3f V, 29,4 V ->%.3f V ở ADC (trần 3,3)'%(16.8/11,29.4/11)); print('3,3 V buck: %.3f V (Vfb 0,6 +-2%% -> %.2f-%.2f)'%(.6*(1+162/36),.588*(1+162*.99/36.36),.612*(1+162*1.01/35.64)))
# BOOT0, NRST, HSE
o=run('rst\nV1 v 0 PWL(0 0 1m 3.3)\nR1 v n 40k\nC1 n 0 100n\n.tran 10u 30m'); k=(o['n']>.7*3.3).argmax(); print('NRST lên mức 1 sau %.1f ms'%(o['time'][k]*1e3)); print('BOOT0 khi thả nút %.2f V, khi nhấn 3,3 V qua 10k'%0); cl=12*12/24
for st in(3,5): print('HSE: tải thạch anh = %.0f pF (cần 9 pF), stray %d pF -> lệch khoảng %+.0f ppm'%(cl+st,st,(9-cl-st)*8))
