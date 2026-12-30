"""Mạch và vị trí cố định của bo ESC rời Machimito. Toạ độ mm nhìn từ mặt trên, gốc ở góc trái trên.
Mặt trên = ESC một motor. Mặt dưới = bo chia nguồn. Mỗi bo chỉ hàn một mặt."""
from dataclasses import dataclass
import sys
L,W=34.0,35.0
G,V,B,P='GND','V3','BUS','VG'
Y=[3.25,8.95,14.65,20.35,26.05,31.75]        # tâm sáu FET, xen kẽ dưới (LS) / trên (HS)
FX,VX,GX,CX=9.9,6.2,13.85,15.3              # tâm FET, cột via cổng HS, cột via cổng LS, cột tụ
@dataclass
class Part: ref:str; name:str; fp:str; pins:dict; names:dict; pos:object; side:str; sec:str; lcsc:str=''; near:tuple=()
parts={}; cnt={}; sec=''; side='F'
def part(k,name,fp,nets,pos=None,names=None,lcsc='',near=()):
    cnt[k]=cnt.get(k,0)+1; r=k+str(cnt[k]); pins=nets if isinstance(nets,dict) else {str(i+1):n for i,n in enumerate(nets)}
    nm=names.split() if names else ['~']*len(pins); assert len(nm)==len(pins),(r,name)
    parts[r]=Part(r,name,fp,pins,dict(zip(pins,nm)),pos,side,sec,lcsc,near); return r
M={'0402':'1005','0603':'1608','0805':'2012','1206':'3216'}
def R(v,a,b,pos=None,s='0402',c='',near=()): return part('R',v,f'Resistor_SMD:R_{s}_{M[s]}Metric',[a,b],pos,None,c,near)
def C(v,a,b,pos=None,s='0402',c='',near=()): return part('C',v,f'Capacitor_SMD:C_{s}_{M[s]}Metric',[a,b],pos,None,c,near)
def pad(name,net,x,y,w,h): return part('J',name,f'esc:Pad_{w:g}x{h:g}',[net],(x,y,0))
PADS=[(4.7,8.6),(5.2,10.6),(1.8,2.0),(11.4,5.8),(4.9,9.4),(4.3,7.2),(4.7,4.2),(1.3,1.6)]
def make(rows='ABC',chan='ABC'):
    """rows: pha nào ở hàng nào từ trên xuống. chan: pha nào dùng kênh 1, 2, 3 của driver."""
    global sec,side
    parts.clear(); cnt.clear(); side='F'
    sec='1  Tầng công suất'
    for i,ph in enumerate(rows):
        yl,yh=Y[2*i],Y[2*i+1]; n='PH_'+ph
        F='Package_SON:Infineon_PG-TDSON-8_6.15x5.15mm'
        part('Q','BSC007N04LS6',F,[n,n,n,'GH_'+ph,B],(FX,yh,0),'S S S G D','C534274')
        part('Q','BSC007N04LS6',F,[G,G,G,'GL_'+ph,n],(FX,yl,180),'S S S G D','C534274')
        pad(ph,n,2.85,(yl+yh)/2,4.7,8.6)
    pad('BAT -',G,30.9,5.8,5.2,10.6); pad('BAT +',B,30.9,W-5.8,5.2,10.6)
    for i in range(5):
        up=i%2==0      # hàng trên của ranh giới i là LS (GND) khi i chẵn
        C('10u 35V',*( (B,G) if up else (G,B)),(CX,(Y[i]+Y[i+1])/2,90),'1206','C49451565')
    sec='2  Driver cổng'
    a,b,c=chan
    U=part('U','FD6288Q','Package_DFN_QFN:QFN-24-1EP_4x4mm_P0.5mm_EP2.7x2.7mm',
      ['LI_'+a,'LI_'+b,'LI_'+c,P,None,G,None,None,'OL_'+c,'OL_'+b,'OL_'+a,'PH_'+c,'OH_'+c,'VB_'+c,'PH_'+b,'OH_'+b,'VB_'+b,'PH_'+a,'OH_'+a,'VB_'+a,None,'HI_'+a,'HI_'+b,'HI_'+c,G],
      None,'LIN1 LIN2 LIN3 VCC NC COM NC NC LO3 LO2 LO1 VS3 HO3 VB3 VS2 HO2 VB2 VS1 HO1 VB1 NC HIN1 HIN2 HIN3 EP','C54423134')
    pin={ph:(11-i,19-3*i,20-3*i,18-3*i) for i,ph in enumerate(chan)}   # LO, HO, VB, VS
    for ph in chan:
        lo,ho,vb,vs=pin[ph]
        R('4R7','OH_'+ph,'GH_'+ph,c='C2906942',near=((1,U,ho,1),)); R('4R7','OL_'+ph,'GL_'+ph,c='C2906942',near=((1,U,lo,1),))
        C('1u 25V','VB_'+ph,'PH_'+ph,c='C52923',near=((1,U,vb,3),(2,U,vs,3)))
        part('D','1N4148WS','Diode_SMD:D_SOD-323',['VB_'+ph,P],None,'K A','C2128')
    C('10u 25V',P,G,s='0603',c='C96446',near=((1,U,4,3),(2,U,6,1)))
    sec='3  Nguồn 9 V và 3,3 V'
    r9=part('U','78L09','Package_TO_SOT_SMD:SOT-89-3',[P,G,B],None,'OUT GND IN','C22458782')
    r3=part('U','HT7533-1','Package_TO_SOT_SMD:SOT-89-3',[G,P,V],None,'GND VIN VOUT','C14289')
    C('100n 50V',B,G,c='C307331',near=((1,r9,3,3),)); C('1u 25V',P,G,c='C52923',near=((1,r9,1,2),)); C('1u 25V',P,G,c='C52923',near=((1,r3,2,2),)); C('10u 10V',V,G,s='0603',c='C19702',near=((1,r3,3,3),))
    sec='4  Vi điều khiển AM32'
    s='V3 x x RST V3 Z_C VN SIG VBS Z_B Z_A GND LI_C LI_B LI_A x V3 HI_C HI_B HI_A x x DIO CLK x x x x TX x GND x GND'.split()
    m=part('U','AT32F421K8U7','Package_DFN_QFN:QFN-32-1EP_5x5mm_P0.5mm_EP3.3x3.3mm',[None if k=='x' else k for k in s],None,
      'VDD PF0 PF1 NRST VDDA PA0 PA1 PA2 PA3 PA4 PA5 PA6 PA7 PB0 PB1 PB2 VDD PA8 PA9 PA10 PA11 PA12 PA13 PA14 PA15 PB3 PB4 PB5 PB6 PB7 BOOT0 PB8 VSS','C2965611')
    for p in(1,5,17): C('100n',V,G,c='C307331',near=((1,m,p,4),))
    C('1u 25V',V,G,c='C52923',near=((1,m,5,1.5),)); C('10n','RST',G,c='C15195',near=((1,m,4,1),))
    R('33','SIN','SIG',c='C25105',near=((2,m,8,1),))
    part('D','BAT54WS','Diode_SMD:D_SOD-323',['TX','TLO'],None,'K A','C3040452')
    for i,n in enumerate(('SIN',G,'TLO')): pad(('SIG','GND','TLM')[i],n,32.6,15.0+2.5*i,1.8,2.0)
    part('J','SWD','esc:SWD4',[V,G,'DIO','CLK'],(24.7,1.5,0),'3V3 GND DIO CLK')
    sec='5  Đo điện áp ngược và điện áp pin'
    for i,ph in enumerate('ABC'):
        q={'A':11,'B':10,'C':6}[ph]
        R('100k','PH_'+ph,'Z_'+ph,c='C25741'); R('10k','Z_'+ph,G,c='C25744',near=((1,m,q,1),)); R('33k','Z_'+ph,'VN',c='C25779')
    R('100k',B,'VBS',c='C25741'); R('10k','VBS',G,c='C25744'); C('10n','VBS',G,c='C15195',near=((1,m,9,1),))
    # ---------- mặt dưới: chỉ hàn ở bo chia nguồn ----------
    side='B'; sec='6  Bo chia nguồn: pin vào, đo dòng, ra bốn ESC'
    pad('PIN -',G,6.2,3.4,11.4,5.8); pad('PIN +','BRAW',2.95,W-5.2,4.9,9.4)
    part('R','0.2mR 3920','esc:R_3920_Kelvin',['BRAW',B,'SHP','SHN'],(12.2,30.05,0),'I+ I- S+ S-','C558625')
    for x,y,w,h in ((20.5,2.6,4.7,4.2),(25.75,2.6,4.7,4.2),(31.35,4.4,4.3,7.2),(31.35,12.8,4.3,7.2)): pad('-',G,x,y,w,h)
    for x,y,w,h in ((20.5,2.6,4.7,4.2),(25.75,2.6,4.7,4.2),(31.35,4.4,4.3,7.2),(31.35,12.8,4.3,7.2)): pad('+',B,x,W-y,w,h)
    part('D','SMBJ18A','Diode_SMD:D_SMB',[B,G],(25.0,26.3,180),'K A','C5372700')
    sec='7  Bo chia nguồn: tín hiệu về FC'
    part('J','FC','Connector_JST:JST_GH_SM08B-GHS-TB_1x08-1MP_P1.25mm_Horizontal',{**{str(i+1):n for i,n in enumerate(['VBAT_S',G,'CUR','TLM','M1','M2','M3','M4'])},'MP':G},(3.05,17.5,-90),'BAT GND CUR TLM M1 M2 M3 M4 MP','C42376901')
    R('1k',B,'VBAT_S',(10.1,21.25,0),'1206','C4410')
    part('U','INA180A2','Package_TO_SOT_SMD:SOT-23-5',['IRAW',G,'SHP','SHN','V3P'],(10.95,24.7,-90),'OUT GND IN+ IN- VS','C192764')
    R('100','IRAW','CUR',(7.5,23.4,0),c='C25076'); C('100n','CUR',G,(7.5,24.5,0),c='C307331'); R('4k7','V3P','TLM',(7.5,25.6,0),c='C25900')
    R('2k2',B,'V3P',(19.6,22.4,0),'0805','C17520'); part('D','BZT52C3V3S','Diode_SMD:D_SOD-323',['V3P',G],(19.6,24.7,0),'K A','C2826492'); C('1u 25V','V3P',G,(19.6,26.3,0),c='C52923')
    for i,k in enumerate((4,3,2,1)):
        for x,t,n in ((8.4,str(k),'M%d'%k),(10.1,'G',G),(11.8,'T','TLM')): pad(t,n,x,11.0+2.4*i,1.3,1.6)
    return parts
