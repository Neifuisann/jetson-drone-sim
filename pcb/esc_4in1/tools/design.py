"""Electrical source and component placement. Coordinates in mm, seen through top."""
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class Part:
    ref: str
    name: str
    fp: str
    pins: dict
    names: dict
    pos: tuple
    section: str
    order: str

G='GND'
V='V3'
M='BUS'
FET='Package_SON:Infineon_PG-TDSON-8_6.15x5.15mm'
QFN='Package_DFN_QFN:QFN-32-1EP_5x5mm_P0.5mm_EP'
SOT='Package_TO_SOT_SMD:SOT-23-'
parts={}
counts=defaultdict(int)

def part(kind,name,fp,nets,pos,names='',order=''):
    counts[kind]+=1
    ref=kind+str(counts[kind])
    pins={str(i+1):v for i,v in enumerate(nets)} if isinstance(nets,list) else nets
    labels=names.split() if names else ['~']*len(pins)
    assert len(pins)==len(labels),(ref,name,pins,labels)
    parts[ref]=Part(ref,name,fp,pins,dict(zip(pins,labels)),pos,section,order)
    return ref

def cap(name,a,b,pos,size='0402'):
    part('C',name,'Capacitor_SMD:C_'+size+'_'+metric[size]+'Metric',[a,b],pos)
metric={'0402':'1005','0603':'1608','0805':'2012','1206':'3216','1210':'3225'}
def res(name,a,b,pos,size='0402'):
    part('R',name,'Resistor_SMD:R_'+size+'_'+metric[size]+'Metric',[a,b],pos)
def mos(g,d,s,pos):
    if 'inverter' in section:
        return part('Q','BSC007N04LS6',FET,[s,s,s,g,d],pos,'S S S G D','BSC007N04LS6ATMA1')
    return part('Q','BSC010N04LS6',''+FET,[s,s,s,g,d],pos,'S S S G D','BSC010N04LS6ATMA1 / C7220836')
def gh(name,nets,pos):
    n=len(nets)
    part('J',name,f'Connector_JST:JST_GH_SM{n:02}B-GHS-TB_1x{n:02}-1MP_P1.25mm_Horizontal',
         {**{str(i+1):k for i,k in enumerate(nets)},'MP':G},pos,order=f'SM{n:02}B-GHS-TB')
def land(name,net,x,y,size='Power'):
    return part('J',name,'Stack:'+size,[net],(x,y,0,'F'))
def hole():
    global section
    section='00   /   69 x 47 mm    •    M3'
    for x,y in [(4,4),(73,4),(4,51),(73,51)]:
        part('H','M3','MountingHole:MountingHole_3.2mm_M3',{},(x,y,0,'F'))

def esc():
    global section
    hole()
    section='01   /   Flight controller   •   ESC1 and sensor link'
    gh('ESC1',[ 'VBAT_S',G,'CUR','TLM','M1','M2','M3','M4'],(38.5,3.2,180,'B'))
    gh('LINK',[G,'CUR','SCL','SDA'],(38.5,51.8,0,'B'))
    res('1k 0.5W',M,'VBAT_S',(29,3,90,'B'),'1206')
    res('4k7',V,'TLM',(48,3,90,'B'))
    cap('10n','CUR',G,(45,51,0,'B'))
    for x in (0,77):
        for y in (3.4,51.6):
            land('DC+',M,abs(x-23),y)
            land('DC-',G,abs(x-13),y)
    section='02   /   Local logic supply   •   3.32 V'
    def b(x,y,a=0): return (x,y,a,'B')
    part('U','LMR36510ADDAR','Package_SO:SOIC-8-1EP_3.9x4.9mm_P1.27mm_EP2.41x3.05mm',
         [G,M,M,None,'FB','VCC','BST','SW',G],b(39,24),'PGND VIN EN PG FB VCC BOOT SW EP')
    cap('100n 50V',M,G,b(43.5,22.8,90),'0603')
    cap('4u7 50V',M,G,b(42.65,19.4,0),'1206')
    cap('1u 16V','VCC',G,b(33.65,25),'0603')
    cap('100n 16V','BST','SW',b(34.7,22.6,90))
    res('46k4 1%',V,'FB',b(33.9,26.65))
    res('20k 1%','FB',G,b(35.7,28))
    part('L','22uH','Inductor_SMD:L_Coilcraft_XAL5050-XXX',['SW',V],b(37,17.6,90),order='XAL5050-223MEC')
    for x in (33,36,39):
        cap('22u 10V',V,G,b(x,12.4,90),'0805')
    for idx in range(4):
        # Rotate the whole left bank by 180 degrees for the two right corners.
        right=idx>=2
        y0=17.9+19.2*(idx%2)
        def p(x,y,a=0,side='B'):
            return (77-x,55-y0-y,a+180,side) if right else (x,y0+y,a,side)
        n=str(idx+1)
        def loc(net):
            return 'M'+n+'_'+net
        section=f'{n}1   /   M{n}    •    inverter and phase terminals'
        for j,ph in enumerate('ABC'):
            y=(j-1)*6.4
            phase=loc(ph)
            mos(loc('GL'+ph),phase,G,p(15,y,0,'F'))
            mos(loc('GH'+ph),M,phase,p(24.5,y,0,'F'))
            part('J','M'+n+ph,'Stack:Phase',[phase],p(4,y,0,'F'))
        section=f'{n}2   /   M{n}    •    DRV8320H   /   6 PWM'
        def netlist(s):
            return [dict(g=G,v=V,m=M,x=None).get(a,loc(a)) for a in s.split()]
        part('U','DRV8320HRTVR',QFN+'3.45x3.45mm',
          netlist('CPH VCP m m GHA A GLA g g GLB B GHB GHC C GLC g FLT g ID VDS x EN g DV HA LA HB LB HC LC g CPL g'),
          p(15,0,0),'CPH VCP VM VDRAIN GHA SHA GLA SLA SLB GLB SHB GHB GHC SHC GLC SLC nFAULT MODE IDRIVE VDS NC EN AGND DVDD INHA INLA INHB INLB INHC INLC PGND CPL EP','C701782')
        cap('47n 50V',loc('CPH'),loc('CPL'),p(18,-3.98,0),'0603')
        cap('1u 25V',loc('VCP'),M,p(19,-1.63,90),'0603')
        cap('100n 50V',M,G,p(20.65,-1.63,90),'0603')
        cap('1u 10V',loc('DV'),G,p(11.35,-2.4,90))
        res('75k',loc('ID'),loc('DV'),p(11.2,1.5,90))
        res('75k',loc('VDS'),G,p(10,1.5,90))
        res('10k',V,loc('FLT'),p(10,-2.4,90))
        res('1k',V,loc('EN'),p(10.8,-.45,180))
        cap('100n',loc('EN'),G,p(8.6,-.45))
        for j in (-1,1):
            cap('10u 50V',M,G,p(18.7,6.1 if j==1 else -7.1,90),'1210')
            cap('10u 50V',M,G,p(8.2,j*5.9,90),'1210')
        part('TP','DRIVE OFF','Stack:Pogo2',[loc('EN'),G],p(7.0,0,90))
        section=f'{n}3   /   M{n}    •    AM32   /   PA2 passthrough   /   SWD'
        signals=netlist('v x x RST v ZC VN SIG VB ZB ZA g LC LB LA x v HC HB HA FLT x DIO CLK x x x x TX x BOOT x g')
        part('U','AT32F421K8U7',QFN+'3.3x3.3mm',signals,p(25.5,0),
            'VDD PF0 PF1 NRST VDDA PA0 PA1 PA2 PA3 PA4 PA5 PA6 PA7 PB0 PB1 PB2 VDD PA8 PA9 PA10 PA11 PA12 PA13 PA14 PA15 PB3 PB4 PB5 PB6 PB7 BOOT0 PB8 VSS','C2965611')
        for x,y,a in [(29.1,-2,90),(29.1,.3,90),(21.8,1.6,90)]:
            cap('100n',V,G,p(x,y,a))
        cap('1u',V,G,p(27.4,-4.5))
        cap('10n',loc('RST'),G,p(31.0,-1.6,90))
        res('10k',loc('BOOT'),G,p(24.7,-4.5,180))
        res('33','M'+n,loc('SIG'),p(30,2.7))
        part('D','BAT54WS','Diode_SMD:D_SOD-323',[loc('TX'),'TLM'],p(21.6,-4.9,90),'K A')
        part('J','SWD '+n,'Stack:Pogo6',[V,G,loc('DIO'),loc('CLK'),loc('RST'),loc('BOOT')],p(26.8,-7.45))
        section=f'{n}4   /   M{n}    •    BEMF and bus sense   /   temperature'
        for j,ph in enumerate('ABC'):
            x=23.5+2.2*j
            z=loc('Z'+ph)
            res('100k',loc(ph),z,p(x,4.85,180))
            res('10k',z,G,p(x,6.15))
            res('33k',z,loc('VN'),p(x,7.45))
        res('100k',M,loc('VB'),p(30.1,4.85,180))
        res('10k',loc('VB'),G,p(30.1,6.15))
        cap('10n',loc('VB'),G,p(30.1,7.45))
        addr=[(V,G),(V,None),(V,V),(None,V)][idx]
        part('U','TMP100NA/3K',SOT+'6',['SCL',G,addr[0],V,addr[1],'SDA'],p(14,6.2),'SCL GND ADD1 VDD ADD0 SDA')
        cap('100n',V,G,p(11.1,6.3,90))

def power():
    global section
    hole()
    def f(x,y,a=0): return x,y,a,'F'
    def b(x,y,a=0): return x,y,a,'B'
    for i,pack in enumerate('AB'):
        section=f'0{i+1}   /   Pack {pack}   •   4S ideal diode'
        def p(x,y,a=0):
            return f(77-x,55-y,180+a) if i else f(x,y,a)
        bat='BAT'+pack
        land(pack+'+',bat,72 if i else 5,32 if i else 23)
        land(pack+'-',G,72 if i else 5,21 if i else 34)
        for j in range(4):
            mos('OR'+pack,'SUM',bat,p(15,18.5+6*j))
        part('U','LM74700QDBVRQ1',SOT+'6',['CP'+pack,G,bat,'SUM','OR'+pack,bat],p(6,15.5),'VCAP GND EN CATH GATE ANODE')
        cap('1u 25V','CP'+pack,bat,p(6,12.9),'0603')
        cap('100n 50V',bat,G,p(3.2,15.5,90),'0603')
        cap('100n 50V','SUM',bat,p(9.1,15.95,90),'0603')
    section='03   /   DC link   •   100 uOhm   •   10 mV/A'
    part('R','100uR 15W','Stack:Shunt',['SUM',M],f(38.5,27.5,-90),order='WSLP5931L1000FEA')
    part('U','INA293A3IDBVR',SOT+'5',['I_RAW',G,'SUM',M,V],b(38.5,27.5,90),'OUT GND IN+ IN- VS')
    cap('100n',V,G,b(36.45,29.65,90))
    res('100','I_RAW','CUR',b(41,27.5,90))
    cap('100n','CUR',G,b(42.3,27.5,90))
    for x in (0,77):
        for j in [13,22]:
            land('TO ESC -',G,abs(x-j),51.2)
            land('TO ESC +',M,abs(x-j),43.5)
    for x in [26,52]:
        part('D','SMCJ18A','Diode_SMD:D_SMC',[M,G],f(x,33,90),'K A')
        part('J','BULK 35V','Stack:Bulk',[M,G],f(x,24.5),'PLUS NEG')
    section='04   /   Regeneration clamp   •   external pulse resistor'
    land('DUMP+',M,43,51.3)
    land('DUMP-','BRK',34,51.3)
    mos('GATE','BRK',G,f(34,43))
    part('U','TLV3201AIDBVR',SOT+'5',['TRIP',G,'TH','REF',V],f(44,40),'OUT GND IN+ IN- VCC')
    part('U','UCC27517DBVR',SOT+'5',['5B',G,'TRIP',G,'PUSH'],f(40,43,180),'VDD GND IN+ IN- OUT')
    cap('100n',V,G,f(44,37.5))
    cap('1u 10V','5B',G,f(40,45.6),'0603')
    cap('100n','5B',G,f(38.9,40.5))
    res('2R2','PUSH','GATE',f(36.4,46.85),'0603')
    res('10k','GATE',G,f(32,46.6))
    res('100k 0.1%',M,'TH',f(46.8,42.5,90))
    res('10k 0.1%','TH',G,f(45.6,42.5,90))
    res('330k 1%','TRIP','TH',f(43.25,43.35,90))
    res('10k 0.1%',V,'REF',f(46.8,39.7,90))
    res('10k 0.1%','REF',G,f(48,39.7,90))
    cap('10n','REF',G,f(49.2,39.7,90))
    for i,s in enumerate('AB'):
        section=f'0{i+5}   /   BEC {s}   •   5.02 V   /   400 kHz'
        def p(x,y,a=0): return f(x+31*i,y,a)
        out='5'+s
        sw='SW'+s
        part('U','LM61460AASQRJRRQ1','Stack:RJR0014A',
             [out,'REG'+s,G,'FB'+s,None,'RT'+s,M,M,G,sw,G,M,'RB'+s,'BST'+s],
             p(18,8),'BIAS VCC AGND FB PG RT EN VIN1 PGND1 SW PGND2 VIN2 RBOOT CBOOT')
        # Symmetric VIN/PGND pairs per TI EVM
        for y,sy in [(5.25,2.6),(10.75,13.4)]:
            cap('100n 50V',M,G,p(19.15,y))
            cap('4u7 50V',M,G,p(19.25,sy),'1210')
        cap('100n 16V','BST'+s,sw,p(17,5.25))
        res('0','BST'+s,'RB'+s,p(15.8,3.85))
        cap('1u 16V','REG'+s,G,p(14.85,7.2,90),'0603')
        res('33k2','RT'+s,G,p(15.98,11.6,90))
        res('100k 0.1%',out,'FB'+s,p(13.5,9.8,90))
        res('24k9 0.1%','FB'+s,G,p(14.8,9.8,90))
        cap('22p C0G',out,'FB'+s,p(12.2,9.8,90))
        cap('100n',out,G,p(14.4,4.8))
        part('L','4u7 7.4A','Inductor_SMD:L_Wuerth_XHMI-6060',[sw,out],p(24.5,8),order='74439346047')
        for j in range(4):
            cap('22u 16V',out,G,p(30.5,2.7+3.25*j),'1210')
        land(out+' +',out,35+31*i,4,'Out')
        land(out+' -',G,66 if i else 39,10.5 if i else 4,'Out')
    section='07   /   Aux 3V3   •   fan   /   FC power   /   I2C'
    part('U','TPS7A2033PDBVR',SOT+'5',['5A',G,'5A',None,V],b(28,12),'IN GND EN NC OUT')
    cap('2u2','5A',G,b(31,12,90),'0603')
    cap('2u2',V,G,b(25,12,90),'0603')
    gh('POWER1',['5A','5A','CUR','VOL',G,G],b(29,3.2,180))
    res('100k 0.1%',M,'VOL',b(34,8))
    res('10k 0.1%','VOL',G,b(34,9.25))
    cap('100n','VOL',G,b(34,10.5))
    gh('I2C',[None,'SCL','SDA',G],b(41,3.2,180))
    gh('LINK',[G,'CUR','SCL','SDA'],b(38.5,51.8))
    res('3k3',V,'SCL',b(40,8))
    res('3k3',V,'SDA',b(40,9.25))
    part('J','PI FAN','Connector_JST:JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal',
         {'1':'5B','2':'PWM','3':G,'4':'TACH','MP':G},b(54,3.25,180),'5V PWM GND TACH MP')
    res('10k',V,'PWM',b(53,7.15))
    res('10k',V,'TACH',b(55.3,7.15))
    part('TP','FAN','Stack:Pogo2',['PWM','TACH'],b(54,9))
    # A0 and B0 are isolated by resistance. No power path in the balance harness.
    for i,pack in enumerate('AB'):
        section=f'0{i+8}   /   {pack}   •   high impedance 4S balance extension'
        gh('CELL '+pack,[pack+str(j) for j in range(5)],b(13+51*i,51.8))
        for j in range(5):
            x=22.5+42*i-j*3.1
            sense='S'+pack+str(j)
            res('100k 0.05%',pack+str(j),sense,b(x,46,180),'0603')
            res('15k 0.05%',sense,G,b(x,44.4),'0603')
            cap('100n',sense,G,b(x,43))
            if not j:
                res('330k 0.05%',V,sense,b(x,41.5),'0603')
        res('100k 0.05%','BAT'+pack,'MAIN'+pack,b(26+25*i,33),'0603')
        res('15k 0.05%','MAIN'+pack,G,b(26+25*i,34.5),'0603')
        cap('100n','MAIN'+pack,G,b(26+25*i,36))
    section='10   /   ADS1115    •    taps, negative leads and main leads'
    for i,(x,y) in enumerate([(20,30),(57,30),(38.5,37)]):
        inputs=['S'+'AB'[i]+str(k) for k in range(1,5)] if i<2 else ['SA0','SB0','MAINA','MAINB']
        part('U','ADS1115IDGSR','Package_SO:MSOP-10_3x3mm_P0.5mm',
             [[G,V,'SDA'][i],None,G]+inputs+[V,'SDA','SCL'],b(x,y),'ADDR RDY GND A0 A1 A2 A3 VDD SDA SCL')
        cap('100n',V,G,b(x-3.6,y,90))
    # Bleed the instrument rail if only a balance connector is attached.
    res('470',V,G,b(28,14.5),'0603')
    section='11   /   Input transient suppression'
    part('D','SMBJ18CA','Diode_SMD:D_SMB',['BATA',G],b(5,14,90),'A B')
    part('D','SMBJ18CA','Diode_SMD:D_SMB',['BATB',G],b(72,41,-90),'A B')
