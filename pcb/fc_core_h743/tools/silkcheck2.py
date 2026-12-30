# đọc file bo thật: với mỗi chân cổng, chữ in gần nhất phải khớp lưới nối vào chân đó
import pcbnew,math,re
import sys; b=pcbnew.LoadBoard(sys.argv[1]); mm=pcbnew.ToMM
EXP={'5V':r'5V_PER|PM_5V','GND':'GND','TX':r'.*_TX','RX':r'.*_RX','SCL':'.*_SCL','SDA':'.*_SDA','H':'CAN._H','L':'CAN._L','CUR':'PM_CURRENT|ESC._CUR','VOL':'PM_VOLTAGE','BAT':'VBAT_ESC','TLM':'ESC_TLM','NC':'unconnected.*','3V3':r'\+3.3V','DIO':'SWDIO','CLK':'SWCLK',**{'M%d'%i:'M%d'%i for i in range(1,9)}}
NAME={'J7':'TELEM1','J8':'TELEM2','J9':'TELEM3','J10':'UART4','J11':'RC','J6':'GPS|I2C1','J12':'I2C2','J13':'CAN1','J14':'CAN2'}
bad=n=0
for lay in(pcbnew.F_SilkS,pcbnew.B_SilkS):
    T=[t for t in b.Groups() if t.GetName().startswith('PIN:') and list(t.GetItems())[0].GetLayer()==lay]
    for f in b.GetFootprints():
        r=f.GetReference()
        if not re.fullmatch('J([2-9]|1[0-4])',r): continue
        for p in f.Pads():
            if p.GetNumber()=='MP': continue
            c=p.GetPosition(); hz=p.GetBoundingBox().GetWidth()>p.GetBoundingBox().GetHeight()   # pad nằm ngang: các chân xếp dọc
            q=lambda t:(abs(t.GetBoundingBox().GetCenter().y-c.y),abs(t.GetBoundingBox().GetCenter().x-c.x)) if hz else (abs(t.GetBoundingBox().GetCenter().x-c.x),abs(t.GetBoundingBox().GetCenter().y-c.y))
            t=min((t for t in T if q(t)[1]<4.5e6),key=lambda t:q(t)[0]); assert q(t)[0]<3e5,(r,p.GetNumber()); net=re.sub('_J$','',p.GetNetname().lstrip('/')); n+=1
            ok=re.fullmatch(EXP[t.GetName()[4:]],net) and not(r in NAME and re.search('_(TX|RX|SCL|SDA|H|L)$',net) and not re.match(NAME[r],net))
            if not ok: bad+=1; print('SAI',r,p.GetNumber(),net,'chu',t.GetName()[4:])
print('chu in cong: kiem',n,'chan (2 mat), sai',bad)
# độ dài, via
L={}
for t in b.GetTracks():
    k=t.GetNetname().lstrip('/'); a=L.setdefault(k,[0,0]); a[1 if t.GetClass()=='PCB_VIA' else 0]+=1 if t.GetClass()=='PCB_VIA' else mm(t.GetLength())
for k in('SPI1_SCK','SPI1_MISO','SPI1_MOSI','SD_CK','SD_CMD','SD_D0','SD_D1','SD_D2','SD_D3','I2C1_SCL','I2C2_SCL','I2C4_SCL','CAN1_TX','CAN2_TX','M1','M8','HSE_IN','HSE_OUT','USB_DP','USB_DM'): print(k,round(L[k][0]),'mm',L[k][1],'via',end=' | ')
print('\nfootprint',len(b.GetFootprints()),'via',sum(v[1] for v in L.values()))
# đồng lớp trong: chỉ zone, và đếm số mảnh
for l in(pcbnew.In1_Cu,pcbnew.In2_Cu):
    print(b.GetLayerName(l),'day:',sum(t.GetLayer()==l for t in b.GetTracks() if t.GetClass()!='PCB_VIA'),'manh:',[z.GetFilledPolysList(l).OutlineCount() for z in b.Zones() if not z.GetIsRuleArea() and z.IsOnLayer(l)])
