# v0.8: TPD4F003 không mua được -> TPD4E05U06 (chống tĩnh điện) + dãy 4x100 ôm; sửa mã nút BOOT, LED (chạy sau ed7.py)
s=open('sch_v07.py').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:90]); s=s.replace(a,b)
def cut(a,z,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:60]); i=s.index(a); j=s.index(z,i); s=s[:i]+b+s[j:]
cut("                s=['symbol',Q(k),['pin_names',['offset','0.6']]","                libs[k]=s; return s\n            if n in('BMP581'","""                H=lambda fp,ds,de,ref:['symbol',Q(k),['pin_names',['offset','0.6']],['exclude_from_sim','no'],['in_bom','yes'],['on_board','yes'],pr('Reference',ref,False),pr('Value',n,False),pr('Footprint',fp),pr('Datasheet',ds),pr('Description',de)]
                box=lambda w:['symbol',Q(n+'_0_1'),['rectangle',['start',f(-w*U),f(2*U)],['end',f(w*U),f(-2*U)],['stroke',['width','0.254'],['type','default']],['fill',['type','background']]]]
                if n=='TPD4E05U06':      # chân 10, 9, 7, 6 nối thẳng qua chân 1, 2, 4, 5 để dây chạy xuyên dưới IC
                    s=H('Package_SON:USON-10_2.5x1.0mm_P0.5mm','https://www.ti.com/lit/ds/symlink/tpd4e05u06.pdf','4-channel ESD protection 5.5 V, 0.5 pF','U')+[box(2.5),['symbol',Q(n+'_1_1')]+[pn(a,'D%d'%(i+1),3.5,1.5-i,180) for i,a in enumerate('1245')]+[pn(a,'D%d'%(i+1),3.5,1.5-i,180)+[['hide','yes']] for i,a in enumerate(('10','9','7','6'))]+[pn('3','GND',0,-3,90,'power_in'),pn('8','GND',0,-3,90,'passive')+[['hide','yes']]]]
                else:
                    s=H('Resistor_SMD:R_Array_Convex_4x0402','','4 x 100 ohm resistor array','RN')+[box(2.5),['symbol',Q(n+'_1_1')]+[pn(str(i+1),'R%d'%(i+1),-3.5,1.5-i,0) for i in range(4)]+[pn(str(8-i),'R%d'%(i+1),3.5,1.5-i,180) for i in range(4)]]
""")
r("if n=='TPD4F003':","if n in('TPD4E05U06','R4_100'):")
r("(TPD4F003: mỗi kênh 100 ôm, 17 pF, 12 kV chạm)","(TPD4E05U06 + 4x100 ôm)")
r("Mỗi con thay 4 diode chống tĩnh điện, 4 điện trở và 8 tụ. Đặt giữa đầu cắm và MCU.","Thứ tự: đầu cắm, IC chống tĩnh điện, 100 ôm, MCU. Chân 1-10, 2-9, 4-7, 5-6 nối thẳng.")
cut("    c_=S(u_,'fc_core','TPD4F003'","# ---------------- MCU\n","""    x_,y_=8+34.5*(k_%6),145+10.5*(k_//6); e_=S(u_,'fc_core','TPD4E05U06','TPD4E05U06',x_,y_,fp='Package_SON:USON-10_2.5x1.0mm_P0.5mm',lcsc='C138714',rp=(0,-2.8),vp=(1.2,3.0,'left')); gnd(e_.u('3'))
    c_=S('RN%d'%(k_+3),'fc_core','R4_100','4x100',x_+16,y_,fp='Resistor_SMD:R_Array_Convex_4x0402',lcsc='C48442',rp=(0,-2.8),vp=(0,2.8))
    for q_ in range(4):
        a_,d_,o2=e_.u('1245'[q_]),c_.u(str(q_+1)),c_.u(str(8-q_))
        if i_[q_] is None: nc(a_); nc(d_); nc(o2); continue
        wire(a_,d_); label(i_[q_],(a_[0]+.4,a_[1]),0); wire(o2,(o2[0]+1,o2[1])); label(o_[q_],(o2[0]+1,o2[1]),0)
""")
r("('LM66100DCK_OR','TPD4F003',","('LM66100DCK_OR','TPD4E05U06','R4_100',"); r("['rev',Q('0.7')]","['rev',Q('0.8')]")
r("C110153","C221683"); r("C72043","C2986059"); r("C72041","C2986058")
import re; s=s.replace("P='/home/neifui/Desktop/jetson/pcb/fc_core_h743/'","import os; P=os.environ.get('PRJ','/home/neifui/Desktop/jetson/pcb/fc_core_h743/')")
open('sch.py','w').write(s)
