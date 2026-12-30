# tính góc bù CPL cho từng mã LCSC bằng cách khớp footprint KiCad với footprint LCSC/EasyEDA
import json,math,pcbnew
b=pcbnew.LoadBoard('new/fc_core_h743.kicad_pcb'); mm=1e6; O={}
for f in b.GetFootprints():
    c=f.GetFieldText('LCSC') if f.HasField('LCSC') else ''
    if not c or c in O: continue
    E={}; K={}
    try: r=json.load(open('ee_%s.json'%c))['result']; sh=r['packageDetail']['dataStr']['shape']
    except Exception: print('thiếu',c); continue
    for s in sh:
        a=s.split('~')
        if a[0]=='PAD': E.setdefault(a[8],(float(a[2])*.254,float(a[3])*.254))
    an=f.GetOrientation().AsRadians()
    for p in f.Pads():
        q=p.GetPosition()-f.GetPosition(); x,y=q.x/mm,q.y/mm; K.setdefault(p.GetNumber(),(x*math.cos(an)-y*math.sin(an),x*math.sin(an)+y*math.cos(an)))
    if c=='C2286': E={'1':E['2'],'2':E['1']}          # LED đỏ: LCSC đánh số 1 = anode, ta 1 = cathode
    if f.GetReference().startswith('RN'): O[c]=90; continue      # dãy trở đối xứng
    m=[k for k in K if k in E]; e=[]
    if f.GetReference()=='J1': E['A5'],m=E['A5'],['A5','B5','A8','B8']
    for t in range(4):
        th=t*math.pi/2; R={k:(E[k][0]*math.cos(th)-E[k][1]*math.sin(th),E[k][0]*math.sin(th)+E[k][1]*math.cos(th)) for k in m}; dx=sum(K[k][0]-R[k][0] for k in m)/len(m); dy=sum(K[k][1]-R[k][1] for k in m)/len(m)
        e.append((max(math.hypot(K[k][0]-R[k][0]-dx,K[k][1]-R[k][1]-dy) for k in m),(-90*t)%360))
    e.sort(); assert e[1][0]-e[0][0]>.3,(f.GetReference(),e); O[c]=e[0][1]; 
    if e[0][1]: print(f.GetReference(),c,f.GetFPID().GetLibItemName(),e[0][1])
O={k:v for k,v in O.items() if v}; json.dump(O,open('goc_xoay_lcsc.json','w'),indent=0); print(len(O),'mã cần bù góc')
