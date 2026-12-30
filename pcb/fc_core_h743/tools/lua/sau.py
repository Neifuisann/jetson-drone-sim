# Vẽ lại lụa mặt sau theo lưới chung và mũi tên hướng bay hai mặt. Không đụng dây, pad, chữ mặt trên.
import sys; SRC,DST=sys.argv[1:3]
import pcbnew
from cast import *
from motif import scene
PORTS={'J2':('POWER1',['5V','5V','CUR','VOL','GND','GND']),'J3':('DEBUG',['3V3','TX','RX','DIO','CLK','GND']),
'J4':('ESC1',['BAT','GND','CUR','TLM','M1','M2','M3','M4']),'J5':('ESC2',['NC','GND','CUR','TLM','M5','M6','M7','M8']),
'J6':('GPS',['5V','TX','RX','SCL','SDA','GND']),'J7':('TELEM1',['5V','TX','RX','GND']),'J8':('TELEM2',['5V','TX','RX','GND']),
'J9':('TELEM3',['5V','TX','RX','GND']),'J10':('UART4',['5V','TX','RX','GND']),'J11':('RC',['5V','TX','RX','GND']),'J12':('I2C',['5V','SCL','SDA','GND']),
'J13':('CAN1',['5V','H','L','GND']),'J14':('CAN2',['5V','H','L','GND']),'J15':('microSD',[])}
from muiten import E as muiten
b=pcbnew.LoadBoard(SRC); mm=pcbnew.ToMM; F,B=pcbnew.F_SilkS,pcbnew.B_SilkS; W,YM=77,19.5
for g in list(b.Groups()):
    it=list(g.GetItems())
    if it and (it[0].GetLayer()==B or g.GetName() in('HUONG BAY','PWR','ERR','ARM','PWR hinh','ERR hinh','ARM hinh','CONG:microSD')):
        for x in it: b.Delete(x)
        b.Delete(g)
for g in list(b.GetDrawings()):
    if g.GetLayer()==B: b.Delete(g)
fps={f.GetReference():f for f in b.GetFootprints()}; ALL=[]
def new(lay=B): a=Art(); a.M=[(1,0,0,1,100,60)]; a.lay=lay; return a
def tb(a): q=a.p.BBox(); return mm(q.GetLeft())-100,mm(q.GetTop())-60,mm(q.GetRight())-100,mm(q.GetBottom())-60
def put(a,name):
    p=pcbnew.SHAPE_POLY_SET(a.p); p.Simplify(); ALL.append((name,tb(a),pcbnew.SHAPE_POLY_SET(p),a.lay)); p.Fracture(); G=pcbnew.PCB_GROUP(b); G.SetName(name); b.Add(G)
    for i in range(p.OutlineCount()):
        q=pcbnew.SHAPE_POLY_SET(); q.AddOutline(p.Outline(i)); s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_POLY); s.SetPolyShape(q); s.SetFilled(True); s.SetWidth(0); s.SetLayer(a.lay); b.Add(s); G.AddItem(s)
def centred(mk,x,y,name,lay=B):      # đo khung thật rồi đặt đúng tâm
    a=new(lay); mk(a,0,0); q=tb(a); a=new(lay); mk(a,x-(q[0]+q[2])/2,y-(q[1]+q[3])/2); put(a,name)
ICON=dict(POWER1=ic_bolt,ESC1=ic_prop,ESC2=ic_prop,GPS=ic_pin,TELEM1=ic_wave,TELEM2=ic_wave,TELEM3=ic_wave,RC=ic_joy,I2C=ic_link,CAN1=ic_can,CAN2=ic_can,UART4=ic_chat,DEBUG=ic_bug,microSD=ic_card); SHOW={'POWER1':'POWER'}
# lưới, tính từ mép bo vào: vạch chân đế, tên chân, nhãn cổng. Bốn cạnh dùng chung số đo
BAR,PIN,LEN,HB_=.95,1.3,2.0,2.0; BD=PIN+LEN+.5+HB_/2; AT=lambda sd,u,d:{'T':(u,-8+d),'B':(u,47-d),'L':(d,u),'R':(W-d,u)}[sd]
for r,(nm,pl) in list(PORTS.items())+[('J1',('USB-C',[]))]:
    f=fps[r]; c=f.GetPosition(); cx,cy=mm(c.x)-100,mm(c.y)-60; sd=min((('T',cy+8),('B',47-cy),('L',cx),('R',W-cx)),key=lambda t:t[1])[0]; H_=sd in'TB'; us=[]
    for k,t in enumerate(pl):
        q=[p for p in f.Pads() if p.GetNumber()==str(k+1)][0].GetPosition(); u=mm(q.x)-100 if H_ else mm(q.y)-60; us.append(u)
        w=min(textw(t,.8,.04),LEN-.08); X,Y=AT(sd,u,PIN+w/2); a=new()
        with a.at(X,Y,1,90 if H_ else 0,-1): a.text(t,0,0,.8,fat=.04,maxw=LEN-.08)
        put(a,'PIN:'+t)
    if us:
        a=new(); a.line([AT(sd,min(us)-.62,BAR),AT(sd,max(us)+.62,BAR)],.2); put(a,'VACH:'+nm)
        print(nm,'lệch tâm chân/nhãn %.2f'%(sum(us)/len(us)-(cx if H_ else cy)))
    centred(lambda a,x,y:[a.at(x,y,1,0 if H_ else -90,-1),badge(a,0,0,SHOW.get(nm,nm),ICON.get(nm,ic_plug),HB_ if pl else 1.8),a.M.pop()],*AT(sd,cx if H_ else cy,BD if pl else PIN+LEN/2),'CONG:'+nm)     # cổng không có tên chân (USB-C, microSD): nằm ngay làn tên chân
def sc(a,x,y):
    with a.at(x,y,1.22,0,-1): scene(a)
def ten(a,x,y):
    with a.at(x,y,1,0,-1): a.text('Machimito',0,0,3.0,fat=.175)
def ver(a,x,y):
    with a.at(x,y,1,0,-1): a.text('H743 v0.9',0,0,1.15,fat=.06)
def tam(a,x,y):
    with a.at(x,y,1): muiten(a)
C=W/2; centred(ten,C,1.6,'TEN BO SAU'); centred(ver,C,4.75,'PHIEN BAN'); centred(sc,C,18.7,'TRANG TRI'); centred(lambda a,x,y:[a.at(x,y,1.15),muiten(a),a.M.pop()],C,35.85,'HUONG BAY SAU'); centred(tam,56.2,27.55,'HUONG BAY',F)
# mặt trên: tên ba đèn nằm ngang ngay dưới biểu tượng, nhãn microSD ở phía trên khe thẻ
for t,ic,r in(('PWR',ic_bolt,'D3'),('ERR',ic_oops,'D4'),('ARM',ic_prop,'D5')):
    x=mm(fps[r].GetPosition().x)-100; print(r,x)
    centred(lambda a,X,Y:a.text(t,X,Y,.8,fat=.04,maxw=1.62),x,32.25,t,F)
    def bt(a,X,Y):
        with a.at(X,Y,.6): ic(a,False)
    centred(bt,x,31.02,t+' hinh',F)
centred(lambda a,X,Y:badge(a,X,Y,'microSD',ic_card,1.35),63.55,20.0,'CONG:microSD',F)
A=[(n,q,p) for n,q,p,l in ALL if l==B]; bad=[]
for i,(n,q,p) in enumerate(A):
    if q[0]<.4 or q[2]>76.6 or q[1]<-7.6 or q[3]>46.6: bad.append((n,'mép'))
    for m,o,s in A[i+1:]:
        if q[0]<o[2]+.12 and o[0]<q[2]+.12 and q[1]<o[3]+.12 and o[1]<q[3]+.12:
            t=pcbnew.SHAPE_POLY_SET(p); t.Inflate(120000,pcbnew.CORNER_STRATEGY_ROUND_ALL_CORNERS,5000); t.BooleanIntersection(s)
            if t.Area()>0: bad.append((n,m))
occ=[]
for f in fps.values():
    occ+=[(f.GetReference()+' pad',(mm(p.GetBoundingBox().GetLeft())-100,mm(p.GetBoundingBox().GetTop())-60,mm(p.GetBoundingBox().GetRight())-100,mm(p.GetBoundingBox().GetBottom())-60)) for p in f.Pads()]+[(f.GetReference()+' net',(mm(g.GetBoundingBox().GetLeft())-100,mm(g.GetBoundingBox().GetTop())-60,mm(g.GetBoundingBox().GetRight())-100,mm(g.GetBoundingBox().GetBottom())-60)) for g in f.GraphicalItems() if g.GetLayer()==F]
for n,q,p,l in ALL:
    if l==F: print(n,[round(v,2) for v in q],'chạm:',[o for o,z in occ if q[0]<z[2]+.12 and z[0]<q[2]+.12 and q[1]<z[3]+.12 and z[1]<q[3]+.12])
tho=[(f.GetReference(),(mm(p.GetBoundingBox().GetLeft())-100,mm(p.GetBoundingBox().GetTop())-60,mm(p.GetBoundingBox().GetRight())-100,mm(p.GetBoundingBox().GetBottom())-60)) for f in fps.values() for p in f.Pads() if p.GetDrillSizeX()]
print('mặt sau chạm lỗ/pad xuyên:',[(n,o) for n,q,p in A for o,z in tho if n!='TRANG TRI' and q[0]<z[2]+.15 and z[0]<q[2]+.15 and q[1]<z[3]+.15 and z[1]<q[3]+.15])
print('sát nhau dưới 0,12 mm:',bad); b.Save(DST)
