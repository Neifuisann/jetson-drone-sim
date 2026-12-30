import uuid,math,sys
from sx import *
import os; P=os.environ.get('PRJ','/home/neifui/Desktop/jetson/pcb/fc_core_h743/'); NAME='fc_core_h743'
U=2.54
ns=uuid.UUID('6f1c1f3e-0743-4c0e-8000-000000000743'); _n=[0]
def uid():
    _n[0]+=1; return Q(uuid.uuid5(ns,str(_n[0])))
ROOT=str(uuid.uuid5(ns,'root'))
libs={}; items=[]; pwrn=[0]
f=lambda v:('%.4f'%v).rstrip('0').rstrip('.') or '0'
def f(v):
    s=('%.4f'%v).rstrip('0').rstrip('.'); return '0' if s in('','-0') else s
def libsym(l,n):
    k=l+':'+n
    if k not in libs:
        if l=='fc_core':
            if n=='LSM6DSV16X':
                s=sym('Sensor_Motion','LSM6DSM'); s[1]=Q(k)
                for u in kids(s,'symbol'): u[1]=Q(u[1].replace('LSM6DSM',n))
                for u in kids(s,'symbol'):
                    for p in kids(u,'pin'):
                        if kids(p,'number')[0][1] in('2','3'): p[1]='passive'
                for p in kids(s,'property'):
                    if p[1]=='Value': p[2]=Q(n)
                    if p[1]=='Datasheet': p[2]=Q('https://www.st.com/resource/en/datasheet/lsm6dsv16x.pdf')
                    if p[1]=='Description': p[2]=Q('6-axis IMU, SPI/I2C, LGA-14')
                libs[k]=s; return s
            if n=='BMI088':
                s=sym('Sensor_Motion','BMI088'); s[1]=Q(k)
                for u in kids(s,'symbol'):
                    for p in kids(u,'pin'):
                        if kids(p,'number')[0][1] in('10','15'): p[1]='tri_state'
                libs[k]=s; return s
            if n in('TPD4E05U06','R4_100'):
                pn=lambda k,nm,x,y,a,t='passive':['pin',t,'line',['at',f(x*U),f(y*U),str(a)],['length',f(U)],['name',Q(nm),eff(1.0)],['number',Q(k),eff(1.0)]]
                pr=lambda k,v,h=True:['property',Q(k),Q(v),['at','0','0','0']]+([['hide','yes']] if h else [])+[eff(1.27)]
                H=lambda fp,ds,de,ref:['symbol',Q(k),['pin_names',['offset','0.6']],['exclude_from_sim','no'],['in_bom','yes'],['on_board','yes'],pr('Reference',ref,False),pr('Value',n,False),pr('Footprint',fp),pr('Datasheet',ds),pr('Description',de)]
                box=lambda w:['symbol',Q(n+'_0_1'),['rectangle',['start',f(-w*U),f(2*U)],['end',f(w*U),f(-2*U)],['stroke',['width','0.254'],['type','default']],['fill',['type','background']]]]
                if n=='TPD4E05U06':      # chân 10, 9, 7, 6 nối thẳng qua chân 1, 2, 4, 5 để dây chạy xuyên dưới IC
                    s=H('Package_SON:USON-10_2.5x1.0mm_P0.5mm','https://www.ti.com/lit/ds/symlink/tpd4e05u06.pdf','4-channel ESD protection 5.5 V, 0.5 pF','U')+[box(2.5),['symbol',Q(n+'_1_1')]+[pn(a,'D%d'%(i+1),3.5,1.5-i,180) for i,a in enumerate('1245')]+[pn(a,'D%d'%(i+1),3.5,1.5-i,180)+[['hide','yes']] for i,a in enumerate(('10','9','7','6'))]+[pn('3','GND',0,-3,90,'power_in'),pn('8','GND',0,-3,90,'passive')+[['hide','yes']]]]
                else:
                    s=H('Resistor_SMD:R_Array_Convex_4x0402','','4 x 100 ohm resistor array','RN')+[box(2.5),['symbol',Q(n+'_1_1')]+[pn(str(i+1),'R%d'%(i+1),-3.5,1.5-i,0) for i in range(4)]+[pn(str(8-i),'R%d'%(i+1),3.5,1.5-i,180) for i in range(4)]]
                libs[k]=s; return s
            if n in('BMP581','MMC5983MA'):
                r_=parse(open('/home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.kicad_sym').read()); r_=r_ if r_[0]=='kicad_symbol_lib' else r_[0]
                s=copy.deepcopy([q_ for q_ in kids(r_,'symbol') if q_[1]==n][0]); s[1]=Q(k)
                if n=='BMP581':
                    for u in kids(s,'symbol'):
                        for p in kids(u,'pin'):
                            if kids(p,'number')[0][1]=='5': p[1]='passive'
                libs[k]=s; return s
            s=sym('Power_Management','LM66100DCK'); s[1]=Q(k)
            for u in kids(s,'symbol'): u[1]=Q(u[1].replace('LM66100DCK','LM66100DCK_OR'))
            for u in kids(s,'symbol'):
                for p in kids(u,'pin'):
                    if kids(p,'number')[0][1]=='6': p[1]='passive'
        else: s=sym(l,n)
        libs[k]=s
    return libs[k]
def eff(size=1.27,just=None,bold=False):
    e=['effects',['font',['size',f(size),f(size)]]+([['bold','yes']] if bold else [])]
    if just: e.append(['justify']+just.split())
    return e
class S:
    def __init__(s,ref,l,n,val,x,y,rot=0,mir=False,fp='',lcsc='',rp=None,vp=None,mpn=None,small=1.1):
        L=libsym(l,n); s.x,s.y,s.rot,s.mir=x*U,y*U,rot,mir; s.P=pins(L); s.ref=ref
        it=['symbol',['lib_id',Q(l+':'+n)],['at',f(s.x),f(s.y),str(rot)]]
        if mir: it.append(['mirror','y'])
        pw=l=='power'
        it+=[['unit','1'],['exclude_from_sim','no'],['in_bom','no' if pw or n=='MountingHole' else 'yes'],['on_board','yes'],['dnp','no'],['uuid',uid()]]
        swap=90 if rot in(90,270) else 0
        def prop(k,v,pos,hide=False,just=None,size=small):
            px,py=pos; return ['property',Q(k),Q(v),['at',f(px),f(py),str(swap)]]+([['hide','yes']] if hide else [])+[eff(size,just)]
        if pw:
            d=1 if n in('GND',) else -1
            vp=vp or (0,d*1.55 if n!='PWR_FLAG' else -1.9)
            it+=[prop('Reference',ref,(s.x,s.y),True),prop('Value',val,(s.x+vp[0]*U,s.y+vp[1]*U),hide=(n=='PWR_FLAG'))]
        else:
            def two(p,default):
                p=p or default; j=p[2] if len(p)>2 else None; return (s.x+p[0]*U,s.y+p[1]*U),j
            vert=len(s.P)==2 and abs(s.pt('1')[0]-s.pt('2')[0])<.01
            o=1.05 if n=='C' else .75
            if vert: dr,dv=(o,-0.45,'left'),(o,0.45,'left')
            else: dr,dv=(0,-1.0),(0,1.0)
            a,j=two(rp,dr); b,k=two(vp,dv)
            if rot in(180,90) or (mir and rot==0):
                fl={'left':'right','right':'left',None:None}; j,k=fl[j],fl[k]
            it+=[prop('Reference',ref,a,just=j),prop('Value',val,b,just=k)]
        it+=[prop('Footprint',fp,(s.x,s.y),True),prop('Datasheet',([str(p[2]) for p in kids(L,'property') if p[1]=='Datasheet'] or ['~'])[0],(s.x,s.y),True)]
        if lcsc: it.append(prop('LCSC',lcsc,(s.x,s.y),True))
        if mpn: it.append(prop('MPN',mpn,(s.x,s.y),True))
        for k in s.P: it.append(['pin',Q(k),['uuid',uid()]])
        it.append(['instances',['project',Q(NAME),['path',Q('/'+ROOT),['reference',Q(ref)],['unit','1']]]])
        items.append(it)
    def pt(s,n):
        x,y=s.P[n][:2]; a=math.radians(s.rot); X=x*math.cos(a)-y*math.sin(a); Y=x*math.sin(a)+y*math.cos(a)
        if s.mir: X=-X
        return (round(s.x+X,4),round(s.y-Y,4))
    def u(s,n): p=s.pt(n); return (p[0]/U,p[1]/U)
def wire(*pts):
    for a,b in zip(pts,pts[1:]):
        if a!=b: items.append(['wire',['pts',['xy',f(a[0]*U),f(a[1]*U)],['xy',f(b[0]*U),f(b[1]*U)]],['stroke',['width','0'],['type','default']],['uuid',uid()]])
def junc(*ps):
    for p in ps: items.append(['junction',['at',f(p[0]*U),f(p[1]*U)],['diameter','0'],['color','0','0','0','0'],['uuid',uid()]])
def label(t,p,rot=0):
    items.append(['label',Q(t),['at',f(p[0]*U),f(p[1]*U),str(rot)],eff(1.27,{0:'left bottom',180:'right bottom',90:'left bottom',270:'right bottom'}[rot]),['uuid',uid()]])
def nc(p): items.append(['no_connect',['at',f(p[0]*U),f(p[1]*U)],['uuid',uid()]])
def pwr(n,p,vp=None):
    pwrn[0]+=1; return S('#PWR%02d'%pwrn[0] if n!='PWR_FLAG' else '#FLG%02d'%pwrn[0],'power',n,n,p[0],p[1],vp=vp)
def gnd(p): return pwr('GND',p)
def text(t,p,size=1.27,bold=False): items.append(['text',Q(t),['exclude_from_sim','no'],['at',f(p[0]*U),f(p[1]*U),'0'],eff(size,'left top',bold),['uuid',uid()]])
def frame(x0,y0,x1,y1,title,note=None):
    items.append(['rectangle',['start',f(x0*U),f(y0*U)],['end',f(x1*U),f(y1*U)],['stroke',['width','0.2'],['type','dash'],['color','90','90','90','1']],['fill',['type','none']],['uuid',uid()]])
    text(title,(x0+.6,y0+.5),2.0,True)
    if note: text(note,(x0+.6,y1-.5-1.0*(note.count('\\n')+1)*.78),1.2)
CFP={'0402':'Capacitor_SMD:C_0402_1005Metric','0603':'Capacitor_SMD:C_0603_1608Metric','0805':'Capacitor_SMD:C_0805_2012Metric'}
CL={'100nF':('0402','C307331'),'1uF':('0402','C52923'),'12pF':('0402','C1547'),'2.2uF':('0603','C23630'),'4.7uF':('0603','C19666'),'10uF':('0805','C15850'),'22uF':('0805','C45783')}
RL={'47k':'C25792','100k':'C25741','120':'C25079','2.2k':'C25879','10k':'C25744','1k':'C11702','5.1k':'C25905','162k':'C54068','36k':'C517690','22k':'C25768','33k':'C25779'}
def C(ref,v,x,ytop,g=True):
    c=S(ref,'Device','C',v.strip('~'),x,ytop+1.5,fp=CFP[CL[v][0]],lcsc=CL[v][1])
    if g: gnd((x,ytop+3))
    return c
CL['1uF~']=('0603','C15849'); RX={'1 0603':('1','0603','C22936'),'0.33 0805':('0.33','0805','C52548')}
def RP(ref,k,x,y,rot=0): v,p,l=RX[k]; return S(ref,'Device','R',v,x,y,rot,fp={'0603':'Resistor_SMD:R_0603_1608Metric','0805':'Resistor_SMD:R_0805_2012Metric'}[p],lcsc=l)
def PACK(ref,v,lcsc,x,y,ch):       # dãy 4 điện trở; ch = 4 cặp (bên trái, bên phải), None = để hở
    q=S(ref,'Device','R_Pack04',v,x,y,0,fp='Resistor_SMD:R_Array_Convex_4x0402',lcsc=lcsc,rp=(3,-.6,'left'),vp=(3,.6,'left'))
    for i,(a,b) in enumerate(ch):
        for n_,l_ in ((str(i+1),a),(str(8-i),b)):
            p_=q.u(n_)
            if l_ is None: nc(p_); continue
            if l_=='+3.3V': up=globals().setdefault('_up',{}).setdefault(ref,[]); up.append(p_); continue
            d_=(0,-1) if abs(p_[1]-y)>abs(p_[0]-x) and p_[1]<y else (0,1) if abs(p_[1]-y)>abs(p_[0]-x) else (-1,0) if p_[0]<x else (1,0)
            e_=(p_[0]+d_[0],p_[1]+d_[1]); wire(p_,e_); pwr('+3.3V',e_) if l_=='+3.3V' else label(l_,e_,{(0,-1):90,(0,1):270,(-1,0):180,(1,0):0}[d_])
    up=sorted(globals().get('_up',{}).get(ref,[]))
    if up:
        yb=up[0][1]-1; [wire(p_,(p_[0],yb)) for p_ in up]; [wire((a_[0],yb),(c_[0],yb)) for a_,c_ in zip(up,up[1:])]; [junc((p_[0],yb)) for p_ in up[1:-1]]; pwr('+3.3V',(up[0][0],yb))
    return q
def R(ref,v,x,y,rot=0): return S(ref,'Device','R',v,x,y,rot,fp='Resistor_SMD:R_0402_1005Metric',lcsc=RL[v])

GHL={4:'C189895',6:'C133065',8:'C42376901'}
def GH(ref,n,name,x,y,mir=False,**k):
    c=S(ref,'Connector_Generic_MountingPin','Conn_01x%02d_MountingPin'%n,name,x,y,mir=mir,fp='Connector_JST:JST_GH_SM%02dB-GHS-TB_1x%02d-1MP_P1.25mm_Horizontal'%(n,n),lcsc=GHL[n],**k)
    gnd(c.u('MP')); return c
# ---------------- 1. USB-C
frame(3,6,54,32,'1. USB TYPE-C  (nguồn + dữ liệu)','CC1/CC2 kéo xuống 5.1k: báo cho cổng USB biết đây là thiết bị nhận nguồn.\\nF1 chặn chập, D1 chặn xung áp, U2 chặn tĩnh điện trên D+/D-. R38+C46 hãm vọt áp khi cắm nóng.')
J1=S('J1','Connector','USB_C_Receptacle_USB2.0_16P','USB-C 16P',14,18,fp='Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12',lcsc='C165948',rp=(-3.5,-8.6),vp=(2.6,-8.6))
F1=S('F1','Device','Polyfuse','1.1A PPTC',26.5,12,90,fp='Fuse:Fuse_1812_4532Metric',lcsc='C163516')
wire((20,12),(25,12)); label('VBUS_CONN',(20.2,12))
wire((28,12),(32,12),(37,12),(40,12)); 
D1=S('D1','Device','D_TVS','SMF5.0CA',32,13.5,270,fp='fc_core:D_SMF_hep',lcsc='C2980402',rp=(.85,-.45,'left'),vp=(.85,.45,'left')); gnd((32,15))
C('C1','1uF~',37,12); pwr('VBUS',(40,12)); wire((40,12),(42,12)); pwr('PWR_FLAG',(42,12)); junc((32,12),(37,12),(40,12))
label('CC1',(20,14)); label('CC2',(20,15))
wire((20,17),(21,17),(21,18),(20,18)); wire((20,19),(21,19),(21,20),(20,20)); wire((21,18),(26,18)); wire((21,19),(26,19)); junc((21,18),(21,19))
label('USB_CONN_DM',(21.2,18)); label('USB_CONN_DP',(21.2,20-1))
U2=S('U2','Power_Protection','USBLC6-2SC6','USBLC6-2SC6',28,18,fp='Package_TO_SOT_SMD:SOT-23-6',lcsc='C2687116',rp=(1.4,-1.3,'left'),vp=(1.4,2.2,'left'))
pwr('VBUS',(28,16)); gnd((28,21)); wire((30,18),(31,18)); wire((30,19),(31,19)); label('USB_DM',(31,18)); label('USB_DP',(31,19))
nc((20,23)); nc((20,24)); gnd((14,27)); wire((11,27),(14,27))
for r,x,n in (('R1',38,'CC1'),('R2',42.5,'CC2')): 
    R(r,'5.1k',x,20.5); wire((x,19),(x,18)); label(n,(x,18),90); gnd((x,22))
pwr('VBUS',(48,11)); R('R3','22k',48,12.5); R('R4','33k',48,15.5); wire((48,14),(46.5,14)); junc((48,14)); label('VBUS_SENSE',(46.5,14),180); gnd((48,17))
pwr('VBUS',(51,20.5)); RP('R38','1 0603',51,22); C('C46','10uF',51,23.5)
# ---------------- 2. POWER1
frame(3,34,54,58,'2. POWER1  (nguồn 5V từ module, JST-GH 6 chân)','Thứ tự như Pixhawk. Module cấp 5V (4.9-5.5V, tối đa 2A) kèm 2 tín hiệu đo dòng / áp pin (0-3.3V).\\nR5 xả điện khi rút module. BATT_V, BATT_I đi qua U24. R39+C47+C48 hãm vọt áp khi cắm nóng (trần LM66100: 6V).')
J2=GH('J2',6,'POWER1 GH-6',10,44,mir=True,rp=(0,-4.0),vp=(0,-3.2))
wire((12,43),(13,43),(13,42)); junc((13,42))
wire((12,42),(13,42),(20,42),(24.5,42),(28.5,42),(31,42)); junc((20,42),(24.5,42),(28.5,42)); label('PM_5V',(14,42)); pwr('PWR_FLAG',(31,42))
D2=S('D2','Device','D_TVS','SMF5.0CA',20,43.5,270,fp='fc_core:D_SMF_hep',lcsc='C2980402',rp=(.85,-.45,'left'),vp=(.85,.45,'left')); gnd((20,45))
C('C2','1uF~',24.5,42); R('R5','10k',28.5,43.5); gnd((28.5,45))
wire((12,44),(13,44)); wire((12,45),(13,45)); label('PM_CURRENT',(13,44)); label('PM_VOLTAGE',(13,45)); wire((12,46),(12.5,46),(12.5,47)); wire((12,47),(12.5,47)); junc((12.5,47)); gnd((12.5,47))
for c,y,b in (('C3',41,'BATT_V'),('C4',47,'BATT_I')):
    wire((44,y),(46,y)); label(b,(44,y),180); C(c,'1uF',46,y)
label('PM_5V',(20,50),180); RP('R39','0.33 0805',21.5,50,90); wire((23,50),(26,50),(30,50)); junc((26,50)); label('SNUB_PM',(23.2,50)); C('C47','22uF',26,50); C('C48','22uF',30,50)
# ---------------- 3. ORing
frame(56,6,114,32,'3. CHỌN NGUỒN 5V  (2 diode lý tưởng)','U3 (USB) tắt thì chân ST kéo CE của U4 xuống 0, U4 (POWER) bật: hai nguồn bằng áp cũng không bao giờ cùng tắt.\\nĐấu theo hình 17 datasheet LM66100. R37 giữ U4 tắt khi U3 đang bật.')
for r,y,v,o in (('U3',14,'VBUS','PM_5V'),('U4',23,'PM_5V','VBUS')):
    u=S(r,'fc_core','LM66100DCK_OR','LM66100',68,y,fp='Package_TO_SOT_SMD:SOT-363_SC-70-6',lcsc='C2869734',rp=(1.2,-2.5,'left'),vp=(1.0,2.6,'left'))
    for n,yy in ((v,y-1),(o,y+1)):
        wire((63,yy),(65,yy))
        n='OR_ST' if (r,yy)==('U4',y+1) else n
        label(n,(63,yy)) if n!='VBUS' else pwr('VBUS',(63,yy))
    gnd((68,y+3)); label('OR_ST',(71,y+1)) if r=='U3' else nc((71,y+1))
wire((71,13),(75,13),(79,13),(83,13)); wire((71,22),(75,22),(75,13)); junc((75,13),(79,13)); pwr('+5V',(75,13)); C('C5','22uF',79,13); pwr('PWR_FLAG',(83,13))
pwr('+5V',(94,12)); R('R8','10k',94,13.5); R('R9','10k',94,16.5); wire((94,15),(99,15),(101,15)); junc((94,15),(99,15)); C('C6','100nF',99,15); label('SENSE_5V',(101,15)); gnd((94,18))
pwr('VBUS',(83,19.5)); R('R37','47k',83,21); label('OR_ST',(83,22.5),270)
text('Đo 5V: chia đôi còn 2.5V',(90,20.5),1.2)
# ---------------- 4. buck
frame(56,34,114,58,'4. BUCK 5V -> 3.3V  (TLV62569, 2A, 1.5MHz)','Vout = 0.6V x (1 + 162k/36k) = 3.3V.\\nVòng dòng nóng: C7 - U5 - L1 - C8/C9 phải thật nhỏ khi layout.')
U5=S('U5','Regulator_Switching','TLV62569DBV','TLV62569',68,44,fp='Package_TO_SOT_SMD:SOT-23-5',lcsc='C141836',rp=(0,-2.5),vp=(1,2.6,'left'))
wire((60,43),(64,43),(65,43)); wire((64,43),(64,44),(65,44)); junc((60,43),(64,43)); pwr('+5V',(60,43)); C('C7','10uF',60,43); gnd((68,47)); pwr('+5V',(74,48)); C('C49','100nF',74,48)
L1=S('L1','Device','L','2.2uH 3A',74.5,43,90,fp='fc_core:L_TAI-TECH_TMPC0302H_3.5x3.2mm',lcsc='C305199'); wire((71,43),(73,43)); label('SW',(71.2,43))
wire((76,43),(80,43),(86,43),(90.5,43),(95,43),(98,43)); junc((80,43),(86,43),(90.5,43),(95,43),(98,43))
R('R10','162k',80,44.5); R('R11','36k',80,47.5); wire((71,44),(72,44),(72,46),(80,46)); junc((80,46)); label('FB',(73,46)); gnd((80,49))
C('C8','22uF',86,43); C('C9','22uF',90.5,43); pwr('+3.3V',(95,43)); pwr('PWR_FLAG',(98,43))
wire((105,43),(105,46)) if 0 else label('LED_PWR',(105,46),90); D3=S('D3','Device','LED','PWR xanh lá',105,47.5,90,fp='LED_SMD:LED_0603_1608Metric',lcsc='C2986059',rp=(1,-.45,'left'),vp=(1,.45,'left')); gnd((105,49))
# ---------------- 5. MCU decoupling
frame(3,60,114,76,'5. TỤ LỌC NGUỒN CHO MCU','Mỗi chân VDD/VBAT một tụ 100nF đặt sát chân, thêm một tụ 4.7uF chung.  VDDA và VREF+ qua hạt ferrite FB1 để ADC đỡ nhiễu.  VCAP: 2 tụ 2.2uF cho LDO lõi, không nối vào đâu khác.')
xs=[7+5*i for i in range(7)]
for i,x in enumerate(xs): C('C%d'%(10+i),'100nF' if i<6 else '4.7uF',x,65)
wire(*[(x,65) for x in xs]); wire((xs[-1],65),(46,65)); pwr('+3.3V',(7,65)); junc(*[(x,65) for x in xs[1:]])
FB=S('FB1','Device','FerriteBead','120R@100MHz',47.5,65,90,fp='Inductor_SMD:L_0603_1608Metric',lcsc='C85831',vp=(0,1.2))
ax=[53,58,63,68]
wire((49,65),*[(x,65) for x in ax],(73,65)); junc(*[(x,65) for x in ax],(71,65))
for i,x in enumerate(ax): C('C%d'%(17+i),['1uF','100nF','1uF','100nF'][i],x,65)
pwr('+3.3VA',(71,65)); pwr('PWR_FLAG',(73,65))
for i,x in enumerate((86,96)): label('VCAP%d'%(i+1),(x-3,65)); wire((x-3,65),(x,65)); C('C%d'%(21+i),'2.2uF',x,65)
# ---------------- 6. clock
frame(3,78,32,104,'6. THẠCH ANH 16 MHz','CL = 9pF: C = 2 x (9 - 3) = 12pF\\n(3pF là điện dung ký sinh).')
Y1=S('Y1','Device','Crystal_GND24','16MHz 9pF',17,88,fp='Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm',lcsc='C13738',rp=(0,-2.6),vp=(0,-1.8))
wire((7,88),(12,88),(15.5,88)); wire((18.5,88),(22,88),(27,88)); C('C23','12pF',12,88); C('C24','12pF',22,88); junc((12,88),(22,88)); label('HSE_IN',(7,88)); label('HSE_OUT',(27,88),180); gnd((17,90))
for i in range(4): S('H%d'%(i+1),'Mechanical','MountingHole','M3',6+6*i,96,fp='MountingHole:MountingHole_3.2mm_M3',rp=(0,-1.3),vp=(0,1.3))
# ---------------- 7. reset boot
frame(34,78,66,104,'7. BOOT0 và NRST','Nạp DFU: rút hết nguồn, giữ BOOT rồi cắm USB.\\nKhông có nút RESET để tránh bấm nhầm khi bay.\\nNRST: chip tự kéo lên, C25 lọc nhiễu.')
SWF='fc_core:SW_HX_3x4x2-2P'
wire((40,86),(43,86)); C('C25','100nF',40,86); label('NRST',(43,86))
S('SW2','Switch','SW_Push','BOOT',56,86,90,fp=SWF,lcsc='C720477',rp=(-1.9,0),vp=(2.2,0)); pwr('+3.3V',(56,84)); R('R14','10k',56,89.5); gnd((56,91)); wire((56,88),(58,88)); junc((56,88)); label('BOOT0',(58,88))
# ---------------- 8. debug
frame(68,78,92,104,'8. DEBUG  (JST-GH 6 chân)','Thứ tự chân như Pixhawk Debug Mini:\\nSWD để nạp / gỡ lỗi, USART3 là console PX4.')
J3=GH('J3',6,'DEBUG GH-6',86,87,rp=(0,-3.8),vp=(0,-3))
wire((84,85),(80,85)); pwr('+3.3V',(80,85)); wire((84,90),(80,90)); gnd((80,90))
for i,n in enumerate(('CONSOLE_TX','CONSOLE_RX','SWDIO','SWCLK')): wire((77,86+i),(84,86+i)); label(n,(77,86+i))
# ---------------- 9. LED
frame(94,78,114,104,'9. LED TRẠNG THÁI','MCU kéo chân xuống mức 0\\nthì LED sáng.')
for r,d,x,v,l,n in (('R15','D4',97.5,'đỏ','C2286','nLED_RED'),('R16','D5',109.5,'xanh dương','C2986058','nLED_BLUE')):
    label(n+'_A',(x,86),90); S(d,'Device','LED',v,x,87.5,90,fp='LED_SMD:LED_0603_1608Metric',lcsc=l,rp=(1,-.45,'left'),vp=(1,.45,'left')); wire((x,89),(x,94)); label(n,(x,94),90)
PACK('RN2','4x1k','C25726',104,84.5,[('LED_PWR','+3.3V'),('nLED_RED_A','+3.3V'),('nLED_BLUE_A','+3.3V'),(None,None)])
# ---------------- 11. IMU
frame(3,107,66,135,'11. IMU 1  LSM6DSV16X  (SPI1, nguồn riêng)','U7 lọc nhiễu buck cho cảm biến; MCU bật nguồn mọi cảm biến bằng SENS_PWR_EN (mức 1).\\nCùng chân CS / DRDY / SPI1 với IMU chính của Pixhawk 6C.')
U7=S('U7','Regulator_Linear','LP5907MFX-3.3','LP5907-3.3',18,114,fp='Package_TO_SOT_SMD:SOT-23-5',lcsc='C80670',rp=(0,-2.5),vp=(1,2.6,'left'))
wire((6,113),(15,113)); junc((6,113)); pwr('+5V',(6,113)); C('C26','1uF',6,113); label('SENS_PWR_EN',(15,114),180); gnd((18,117))
wire((21,113),(25,113),(27,113)); junc((25,113)); C('C27','1uF',25,113); label('3V3_SENS',(27,113))
U6=S('U6','fc_core','LSM6DSV16X','LSM6DSV16X',42,124,fp='Package_LGA:LGA-14_3x2.5mm_P0.5mm_LayoutBorder3x4y',lcsc='C5267406',rp=(2,-5.4,'left'),vp=(1,5.6,'left'))
for n,y,t in (('1',121,'SPI1_MISO'),('14',125,'SPI1_MOSI'),('13',126,'SPI1_SCK')): wire((36,y),(28,y)); label(t,(28,y))
wire((36,122),(33.5,122),(33.5,123)); wire((36,123),(33.5,123)); gnd((33.5,123)); junc((33.5,123))
wire((36,127),(28,127)); label('IMU1_CS',(28,127))
nc((36,120)); nc((36,124)); nc((48,122)); wire((48,121),(49,121)); label('IMU1_DRDY',(49,121)); gnd((42,130))
wire((42,118),(42,117)); wire((43,118),(43,117)); wire((42,117),(43,117),(56,117),(60.5,117)); junc((43,117),(56,117)); label('3V3_SENS',(46,117)); C('C28','100nF',56,117); C('C29','100nF',60.5,117)
# ---------------- 12. IMU 2
frame(69,107,115,135,'12. IMU 2  BMI088  (SPI1, chịu rung tốt)','Trong BMI088 gyro và gia tốc là hai chip: hai chân CS, hai chân DRDY.\\nPS nối GND = gyro chạy SPI. Chân như IMU 2 của Pixhawk 6C.')
U8=S('U8','fc_core','BMI088','BMI088',92,123,fp='Package_LGA:Bosch_LGA-16_4.5x3mm_P0.5mm_LayoutBorder7x1y_ClockwisePinNumbering',lcsc='C194919',rp=(2,-5.4,'left'),vp=(2,5.6,'left'))
wire((87,120),(80,120)); label('IMU2_ACC_CS',(80,120))
wire((87,121),(80,121)); label('IMU2_GYR_CS',(80,121))
wire((87,122),(80,122)); label('SPI1_SCK',(80,122)); wire((87,123),(80,123)); label('SPI1_MOSI',(80,123))
wire((87,124),(85.5,124),(80,124)); label('SPI1_MISO',(80,124)); wire((87,125),(85.5,125),(85.5,124)); junc((85.5,124))
wire((87,127),(85.5,127)); gnd((85.5,127)); gnd((91,129)); gnd((93,129)); nc((97,122)); nc((97,126))
wire((97,120),(98,120)); label('IMU2_ACC_DRDY',(98,120)); wire((97,124),(98,124)); label('IMU2_GYR_DRDY',(98,124))
wire((91,117),(91,116)); wire((93,117),(93,116)); wire((91,116),(93,116),(107.5,116),(111.5,116)); junc((93,116),(107.5,116)); label('3V3_SENS',(96,116)); C('C30','100nF',107.5,116); C('C31','100nF',111.5,116)
# ---------------- 13. khí áp kế + la bàn
frame(119,107,190,135,'13. KHÍ ÁP KẾ BMP581 + LA BÀN MMC5983MA  (I2C4)','I2C4 như Pixhawk 6C. Địa chỉ: BMP581 0x46 (SDO nối GND), MMC5983MA 0x30.\\nINT của BMP581 để hở: driver PX4 bật ngõ ra này, nối GND sẽ chập. R20/R21 phải lấy cùng nguồn 3V3_SENS.')
U10=S('U10','fc_core','BMP581','BMP581',136.5,121,fp='fc_core:Bosch_BMP581_LGA-10_2x2mm_P0.5mm',lcsc='C5362283',rp=(-2,-5.6,'left'),vp=(-2,5.8,'left'))
wire((120.5,114),(121,114),(125.5,114),(130,114)); wire((130,114),(130,117),(130,118),(130,120),(131.5,120)); wire((131.5,117),(130,117)); wire((131.5,118),(130,118)); junc((121,114),(125.5,114),(130,117),(130,118)); label('3V3_SENS',(120.5,114))
C('C34','100nF',121,114); C('C35','100nF',125.5,114)
wire((131.5,121),(121,121)); label('I2C4_SCL',(121,121)); wire((131.5,122),(121,122)); label('I2C4_SDA',(121,122)); wire((131.5,123),(130,123)); gnd((130,123)); nc((141.5,119))
wire((141.5,123),(143,123),(143,124),(143,125)); wire((141.5,124),(143,124)); wire((141.5,125),(143,125)); junc((143,124),(143,125)); gnd((143,125))
U9=S('U9','fc_core','MMC5983MA','MMC5983MA',160,121,fp='fc_core:MEMSIC_MMC5983MA_LGA-16_3x3mm_P0.5mm',lcsc='C404329',rp=(-2,-6.6,'left'),vp=(-2,6.8,'left'))
wire((148.5,114),(150,114),(152.5,114)); wire((152.5,114),(152.5,116),(152.5,117),(152.5,119),(154,119)); wire((154,116),(152.5,116)); wire((154,117),(152.5,117)); junc((150,114),(152.5,116),(152.5,117)); label('3V3_SENS',(148.5,114)); C('C33','1uF',150,114)
wire((154,120),(147.5,120)); label('I2C4_SCL',(147.5,120)); wire((154,121),(147.5,121)); label('I2C4_SDA',(147.5,121)); nc((154,122)); nc((166,116))
wire((154,125),(152.5,125),(152.5,126)); wire((154,126),(152.5,126)); junc((152.5,126)); gnd((152.5,126))
wire((166,118),(169,118)); C('C32','10uF',169,118)
R('R20','2.2k',180.5,118.5); wire((180.5,120),(183,120)); label('I2C4_SCL',(183,120)); label('3V3_SENS',(180.5,117),90)
R('R21','2.2k',176.5,119.5); wire((176.5,121),(183,121)); label('I2C4_SDA',(183,121)); label('3V3_SENS',(176.5,118),90)
# ---------------- 14. ESC
def port(ref,n,name,x,y,sig,**k):
    # chân ở bên trái; sig = tên lưới, 'GND', None (để hở)
    c=GH(ref,n,name,x,y,rp=(2,-(n//2)-.2,'left'),vp=(2,-(n//2)+.8,'left'))
    g=[]
    for i,q in enumerate(sig):
        px,py=c.u(str(i+1))
        if q is None: nc((px,py))
        elif q=='GND': g.append((px,py))
        else: wire((px,py),(px-1,py)); label(q+('_J' if q[0] in 'MTGIUR' or q=='ESC_TLM' else ''),(px-1,py),180)
    for px,py in g:
        if py==c.u(str(n))[1]: wire((px,py),(px-1,py)); gnd((px-1,py))
        else: wire((px,py),(px-8.5,py)); gnd((px-8.5,py))
    return c
frame(163,6,250,42,'14. HAI CỔNG ESC  (JST-GH 8 chân, 8 motor DShot)','Kiểm tra thứ tự chân ESC trước khi cắm: mỗi hãng một kiểu. VBAT chỉ để đo áp pin, không cấp nguồn cho bo.\\nR26/R27 chia 11 lần (36V thành 3.3V), D8 chặn tĩnh điện. CUR tối đa 3.3V. TLM: một dây chung cho mọi ESC (UART8 RX).')
port('J4',8,'ESC1 GH-8',178,15,['VBAT_ESC','GND','ESC1_CUR','ESC_TLM','M1','M2','M3','M4'])
port('J5',8,'ESC2 GH-8',178,29,[None,'GND','ESC2_CUR','ESC_TLM','M5','M6','M7','M8'])
wire((193,12),(196,12)); label('VBAT_ESC',(193,12),180); R('R26','100k',196,13.5); S('D8','Diode','SMF33A','SMF33A',190.5,13.5,270,fp='fc_core:D_SMF_hep',lcsc='C353288',rp=(.85,-.45,'left'),vp=(.85,.45,'left')); gnd((190.5,15)); wire((190.5,12),(193,12)); wire((196,15),(200,15),(202,15)); junc((196,15),(200,15)); R('R27','10k',196,16.5); gnd((196,18)); C('C36','100nF',200,15); label('BATT2_V',(202,15))
for cc,y,b_ in (('C37',24,'BATT2_I'),('C38',31,'ESC2_I')):
    wire((198,y),(200,y)); label(b_,(198,y),180); C(cc,'1uF',200,y)
pwr('+5V',(212,14)); wire((212,14),(213.5,14)); S('F2','Device','Polyfuse','1.1A PPTC',215,14,90,fp='Fuse:Fuse_1812_4532Metric',lcsc='C163516'); wire((216.5,14),(219.5,14)); label('5V_F',(217,14)); S('FB2','Device','FerriteBead','120R 3A',221,14,90,fp='Inductor_SMD:L_0805_2012Metric',lcsc='C79382'); wire((222.5,14),(225.5,14)); junc((225.5,14)); C('C39','10uF',225.5,14); label('5V_PER',(229,14)); wire((225.5,14),(229,14)); pwr('PWR_FLAG',(229,14))
text('F2: thiết bị ngoài bị chập thì\\nbo vẫn còn nguồn. Tổng các\\ncổng 5V nên dưới 0.8A.\\nFB2 chặn gợn 5V ra cáp.',(209,20),1.2)
# ---------------- 15. UART, GPS, I2C
frame(163,44,250,82,'15. GPS, UART, I2C  (JST-GH, 5V, tín hiệu 3.3V)','TX/RX nhìn từ phía bo: TX của bo nối RX của thiết bị. Nối chéo.\\nGPS 6 chân như Pixhawk GPS2. RC dùng được cho ELRS/CRSF. R22-R25 kéo lên I2C.')
port('J6',6,'GPS GH-6',178,52,['5V_PER','GPS_TX','GPS_RX','I2C1_SCL','I2C1_SDA','GND'])
port('J12',4,'I2C GH-4',178,64,['5V_PER','I2C2_SCL','I2C2_SDA','GND'])
for k_,(rf,nm,p_) in enumerate((('J7','TELEM1','TELEM1'),('J8','TELEM2','TELEM2'),('J9','TELEM3','TELEM3'),('J10','UART4','UART4'),('J11','RC','RC'))):
    port(rf,4,nm+' GH-4',(200,222)[k_%2],(51,61,71)[k_//2],['5V_PER',p_+'_TX',p_+'_RX','GND'])
for rr,x,y,n_ in (('R22',211,71,'I2C1_SCL'),('R23',215.5,71,'I2C1_SDA'),('R24',220,71,'I2C2_SCL'),('R25',224.5,71,'I2C2_SDA')):
    R(rr,'2.2k',x,y); pwr('+3.3V',(x,y-1.5)); wire((x,y+1.5),(x,y+2)); label(n_,(x,y+2),270)
# ---------------- 16. CAN
frame(163,84,250,104.5,'16. HAI CỔNG CAN  (TJA1051T/3)')
text('R30/R31 120 ôm: bo này nằm ở đầu dây CAN. Chân S nối GND: luôn ở chế độ chạy.',(195,85),1.2)
for k_,(u_,jj,rt,c1,c2,x) in enumerate((('U11','J13','R30','C40','C41',177),('U12','J14','R31','C42','C43',218))):
    nm='CAN%d'%(k_+1)
    u=S(u_,'Interface_CAN_LIN','TJA1051T-3','TJA1051T/3',x,95.5,fp='Package_SO:SOIC-8_3.9x4.9mm_P1.27mm',lcsc='C38695',rp=(1,-4.4,'left'),vp=(1,4.6,'left'))
    for n_,l_ in (('1',nm+'_TX'),('4',nm+'_RX')): a_=u.u(n_); wire(a_,(a_[0]-1,a_[1])); label(l_,(a_[0]-1,a_[1]),180)
    gnd(u.u('8')); gnd(u.u('2')); a_=u.u('5'); wire(a_,(a_[0]-3,a_[1])); pwr('+3.3V',(a_[0]-3,a_[1])); C(c2,'100nF',a_[0]-3,a_[1])
    a_=u.u('3'); wire(a_,(a_[0]-1,a_[1])); label('5V_PER',(a_[0]-1,a_[1]),180); label('5V_PER',(x+9,88.5)); wire((x+9,88.5),(x+14,88.5)); C(c1,'100nF',x+14,88.5)
    h_,l_=u.u('7'),u.u('6'); m_=(h_[1]+l_[1])/2
    wire(h_,(x+8,h_[1]),(x+8,m_-1.5)); wire((x+8,h_[1]),(x+10,h_[1])); wire(l_,(x+8,l_[1])); wire((x+8,m_+1.5),(x+8,l_[1]),(x+10,l_[1]))
    R(rt,'120',x+8,m_); junc((x+8,h_[1]),(x+8,l_[1])); label(nm+'_H',(x+10,h_[1])); label(nm+'_L',(x+10,l_[1]))
    dz=S('D%d'%(6+k_),'Power_Protection','NUP2105L','PESD2CAN',x+15,99.5,0,fp='Package_TO_SOT_SMD:SOT-23',lcsc='C5261081',rp=(2.2,-.4,'left'),vp=(2.2,.5,'left'))
    for n_,l_ in (('1',nm+'_H'),('2',nm+'_L')): a_=dz.u(n_); label(l_,a_,90)
    gnd(dz.u('3'))
    port(jj,4,nm+' GH-4',x+24,96,['5V_PER',nm+'_H',nm+'_L','GND'])
# ---------------- 17. microSD
frame(192,107,250,135,'17. THẺ microSD  (SDMMC2, 4 bit)','PX4 ghi log và lưu nhiệm vụ vào thẻ. RN1 giữ mức cao khi dây rảnh; SD_CMD dùng kéo lên trong MCU.\\nThứ tự chân giống Pixhawk 6C.')
J15=S('J15','Connector','Micro_SD_Card_Det1','microSD',216,118,fp='fc_core:microSD_MiSD-PP-9P-V2',mpn='MiSD-PP-9P-V2',rp=(0,-7.5),vp=(0,-6.6))
for n_,l_ in (('1','SD_D2'),('2','SD_D3'),('3','SD_CMD'),('5','SD_CK'),('7','SD_D0'),('8','SD_D1')): a_=J15.u(n_); wire(a_,(a_[0]-1,a_[1])); label(l_,(a_[0]-1,a_[1]),180)
a_=J15.u('4'); wire(a_,(a_[0]-8,a_[1])); pwr('+3.3V',(a_[0]-8,a_[1])); C('C44','4.7uF',a_[0]-8,a_[1]); wire((a_[0]-8,a_[1]),(a_[0]-11.5,a_[1])); junc((a_[0]-8,a_[1])); C('C45','100nF',a_[0]-11.5,a_[1])
a_=J15.u('6'); wire(a_,(a_[0]-5.5,a_[1])); gnd((a_[0]-5.5,a_[1])); nc(J15.u('9')); gnd(J15.u('SH'))
PACK('RN1','4x47k','C2028',238,116,[('SD_D2','+3.3V'),('SD_D3','+3.3V'),('SD_D0','+3.3V'),('SD_D1','+3.3V')])
# ---------------- 18. lọc nhiễu + chống tĩnh điện
frame(3,138,212,163,'18. LỌC NHIỄU + CHỐNG TĨNH ĐIỆN  (TPD4E05U06 + 4x100 ôm)','Lưới có đuôi _J nằm phía đầu cắm. Thứ tự: đầu cắm, IC chống tĩnh điện, 100 ôm, MCU. Chân 1-10, 2-9, 4-7, 5-6 nối thẳng.')
def J_(n): return n+'_J'
FL=[('U24',['PM_CURRENT',None,None,'PM_VOLTAGE'],['BATT_I',None,None,'BATT_V'])]
FL+=[('U13',[J_(x) for x in('M1','M2','M3','M4')],['M1','M2','M3','M4']),('U14',['ESC1_CUR',None,None,'ESC_TLM_J'],['BATT2_I',None,None,'ESC_TLM']),('U15',[J_(x) for x in('M5','M6','M7','M8')],['M5','M6','M7','M8']),('U16',['ESC2_CUR',None,None,'ESC_TLM_J'],['ESC2_I',None,None,'ESC_TLM'])]
FL+=[('U17',['GPS_TX_J','GPS_RX_J','I2C1_SCL_J','I2C1_SDA_J'],['GPS_TX','GPS_RX','I2C1_SCL','I2C1_SDA'])]
for u_,(a_,b_) in (('U18',('TELEM1_TX','TELEM1_RX')),('U19',('TELEM2_TX','TELEM2_RX')),('U20',('TELEM3_TX','TELEM3_RX')),('U21',('UART4_TX','UART4_RX')),('U22',('RC_TX','RC_RX')),('U23',('I2C2_SCL','I2C2_SDA'))): FL.append((u_,[J_(a_),None,None,J_(b_)],[a_,None,None,b_]))
for k_,(u_,i_,o_) in enumerate(FL):
    x_,y_=8+34.5*(k_%6),145+10.5*(k_//6); e_=S(u_,'fc_core','TPD4E05U06','TPD4E05U06',x_,y_,fp='Package_SON:USON-10_2.5x1.0mm_P0.5mm',lcsc='C138714',rp=(0,-2.8),vp=(1.2,3.0,'left')); gnd(e_.u('3'))
    c_=S('RN%d'%(k_+3),'fc_core','R4_100','4x100',x_+16,y_,fp='Resistor_SMD:R_Array_Convex_4x0402',lcsc='C48442',rp=(0,-2.8),vp=(0,2.8))
    for q_ in range(4):
        a_,d_,o2=e_.u('1245'[q_]),c_.u(str(q_+1)),c_.u(str(8-q_))
        if i_[q_] is None: nc(a_); nc(d_); nc(o2); continue
        wire(a_,d_); label(i_[q_],(a_[0]+.4,a_[1]),0); wire(o2,(o2[0]+1,o2[1])); label(o_[q_],(o2[0]+1,o2[1]),0)
# ---------------- MCU
frame(118,6,160,97,'10. VI ĐIỀU KHIỂN STM32H743VIT6  (LQFP-100)')
text('Chân theo sơ đồ PX4 FMUv6C (Pixhawk 6C).\\nDấu X = chưa dùng, còn trống 18 chân, để dành\\ncho FRAM, còi báo, GPIO.',(118.6,9),1.2)
M=S('U1','MCU_ST_STM32H7','STM32H743VITx','STM32H743VIT6',138,53,fp='Package_QFP:LQFP-100_14x14mm_P0.5mm',lcsc='C114409',rp=(6,-29.6,'left'),vp=(6,-28.6,'left'))
nets={'14':'NRST','94':'BOOT0','12':'HSE_IN','13':'HSE_OUT','55':'CONSOLE_TX','59':'I2C4_SCL','67':'M1','41':'M2','43':'M3','44':'M4','87':'SD_CK','88':'SD_CMD','53':'SD_D0','54':'SD_D1','89':'SD_D2','90':'SD_D3','61':'M5','62':'M6','22':'M7','23':'M8','97':'ESC_TLM','35':'BATT2_V','24':'BATT2_I','15':'ESC2_I',
 '92':'GPS_TX','69':'GPS_RX','95':'I2C1_SCL','93':'I2C1_SDA','46':'I2C2_SCL','47':'I2C2_SDA','38':'TELEM1_TX','37':'TELEM1_RX','80':'TELEM2_TX','83':'TELEM2_RX','86':'TELEM3_TX','25':'TELEM3_RX','78':'UART4_TX','79':'UART4_RX','63':'RC_TX','64':'RC_RX','82':'CAN1_TX','81':'CAN1_RX','52':'CAN2_TX','91':'CAN2_RX','60':'I2C4_SDA','56':'CONSOLE_RX','57':'nLED_RED','58':'nLED_BLUE','48':'VCAP1','73':'VCAP2','28':'SENSE_5V','68':'VBUS_SENSE','70':'USB_DM','71':'USB_DP','29':'SPI1_SCK','30':'SPI1_MISO','31':'SPI1_MOSI','7':'IMU1_CS','5':'IMU1_DRDY','36':'SENS_PWR_EN','8':'IMU2_GYR_CS','4':'IMU2_GYR_DRDY','9':'IMU2_ACC_CS','3':'IMU2_ACC_DRDY','72':'SWDIO','76':'SWCLK','32':'BATT_I','33':'BATT_V'}
seen=set()
for n,(px,py,a,nm,t) in M.P.items():
    x,y=M.u(n); 
    if (x,y) in seen: continue
    seen.add((x,y))
    if n in nets:
        d=-1 if a==0 else 1; wire((x,y),(x+7*d,y)); label(nets[n],(x+7*d,y),0 if d<0 else 180)
    elif nm in('VDD','VBAT','VDDA','VSS','VSSA','VREF+'): pass
    else: nc((x,y))
top=M.u('6')[1]; xs=[M.u(n)[0] for n in ('6','11','27','50','75','100')]
wire(*[(x,top) for x in xs]); pwr('+3.3V',(xs[2],top)); junc(*[(x,top) for x in xs[1:-1]])
xa,ya=M.u('21'); wire((xa,ya),(xa+1.5,ya)); pwr('+3.3VA',(xa+1.5,ya),vp=(.8,-1.5))
xv,yv=M.u('20'); wire((xv,yv),(xv-3,yv)); pwr('+3.3VA',(xv-3,yv))
g=M.u('10'); h=M.u('19'); wire(g,h); gnd(g); pwr('PWR_FLAG',h); 
# ---------------- write
sch=['kicad_sch',['version','20250114'],['generator',Q('eeschema')],['generator_version',Q('10.0')],['uuid',Q(ROOT)],['paper',Q('User'),'660','440'],
 ['title_block',['title',Q('FC CORE H743 - lõi mạch điều khiển bay')],['date',Q('2026-12-26')],['rev',Q('0.9')],['company',Q('STM32H743, 2 IMU, khí áp, la bàn, 14 cổng, microSD')],['comment','1',Q('Tham khảo: Pixhawk 6C Mini (FMUv6C), pcb/rover_drone_h743')]],
 ['lib_symbols']+list(libs.values())]+items+[['sheet_instances',['path',Q('/'),['page',Q('1')]]],['embedded_fonts','no']]

def shift(i):
    if isinstance(i,list):
        if i and i[0] in('at','xy','start','end') and float(i[1])<115.5*U: i[1]=f(float(i[1])+2*U)
        for k in i[1:]: shift(k)
for i in items: shift(i)
out=dump(sch).replace('\\\\n','\\n')
open(P+NAME+'.kicad_sch','w').write(out+'\n')
import copy,json,os
L=[]
for n in('LM66100DCK_OR','TPD4E05U06','R4_100','LSM6DSV16X','BMI088','BMP581','MMC5983MA'):
    q=copy.deepcopy(libs['fc_core:'+n]); q[1]=Q(n); L.append(q)
open(P+'libs/fc_core.kicad_sym','w').write(dump(['kicad_symbol_lib',['version','20241209'],['generator',Q('kicad_symbol_editor')],['generator_version',Q('10.0')]]+L)+'\n')
open(P+'sym-lib-table','w').write('(sym_lib_table\n  (version 7)\n  (lib (name "fc_core")(type "KiCad")(uri "${KIPRJMOD}/libs/fc_core.kicad_sym")(options "")(descr "FC core H743 symbols"))\n)\n')
open(P+'fp-lib-table','w').write('(fp_lib_table\n  (version 7)\n  (lib (name "fc_core")(type "KiCad")(uri "${KIPRJMOD}/libs/fc_core.pretty")(options "")(descr "FC core H743 footprints"))\n)\n')
pro=P+NAME+'.kicad_pro'
if not os.path.exists(pro):
    j=json.load(open(P+'../rover_drone_h743/rover_drone_h743.kicad_pro'))
    j['meta']['filename']=NAME+'.kicad_pro'; j['sheets']=[[ROOT,'Root']]
    d=j['net_settings']['classes'][0]
    d.update(clearance=0.15,track_width=0.2,via_diameter=0.6,via_drill=0.3,diff_pair_width=0.23,diff_pair_gap=0.15)
    def cls(n,pr,**k): c=dict(d); c.update(name=n,priority=pr,**k); return c
    j['net_settings']['classes']=[d,cls('Power',0,track_width=0.5,clearance=0.2),cls('USB',1)]
    j['net_settings']['netclass_patterns']=[{'netclass':'Power','pattern':p} for p in ('VBUS','VBUS_CONN','PM_5V','+5V','SW')]+[{'netclass':'USB','pattern':p} for p in ('USB_*',)]
    r=j['board']['design_settings']; r['rules'].update(min_via_diameter=0.45,min_track_width=0.127,min_clearance=0.127)
    j['board']['design_settings']['drc_exclusions']=[]
    j.setdefault('erc',{}); json.dump(j,open(pro,'w'),indent=2)
