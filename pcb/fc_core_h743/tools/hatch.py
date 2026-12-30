# Lưới mắt cáo chỉ ở mảng đồng GND rộng (lớp 1, lớp 4). Khe nhỏ, sát linh kiện, quanh buck / thạch anh / USB giữ đồng đặc.
# Dùng: hatch2.py <bo vào> <bo ra> <nét> <khe> <bề rộng tối thiểu của mảng, mm>
import pcbnew,sys,numpy as np,cv2
src,dst=sys.argv[1:3]; w,g,R=map(float,sys.argv[3:6]); mm=1e6; H=.05; X0,Y0,W_,H_=0,-8,77,55; nx,ny=int(W_/H),int(H_/H)
b=pcbnew.LoadBoard(src); V=lambda x,y:pcbnew.VECTOR2I(int(round((x+100)*mm)),int(round((y+60)*mm)))
for z in list(b.Zones()):
    if z.GetZoneName().startswith('LUOI_'): b.Delete(z)
KEEP=[(21.5,2.5,34.5,11),(42.5,19.5,50,27),(8,24,27,29.5)]      # buck, thạch anh, USB (chỉ lớp 1)
def ras(ps):
    m=np.zeros((ny,nx),np.uint8); q=pcbnew.SHAPE_POLY_SET(ps); q.Fracture()
    for i in range(q.OutlineCount()):
        o=q.Outline(i); cv2.fillPoly(m,[np.array([((o.CPoint(j).x/mm-100-X0)/H,(o.CPoint(j).y/mm-60-Y0)/H) for j in range(o.PointCount())]).round().astype(np.int32)],1)
    return m
el=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(r/H)+1,)*2); tot={}
for z in [z for z in b.Zones() if z.GetNetname()=='GND' and not z.GetIsRuleArea() and not z.GetAssignedPriority() and (z.IsOnLayer(pcbnew.F_Cu) or z.IsOnLayer(pcbnew.B_Cu))]:
    L=pcbnew.F_Cu if z.IsOnLayer(pcbnew.F_Cu) else pcbnew.B_Cu; m=ras(z.GetFilledPolysList(L)); full=m.sum()
    n,lab,st,_=cv2.connectedComponentsWithStats(1-m,connectivity=4)             # lỗ quanh via lẻ không tính là vật cản
    for i in range(1,n):
        if st[i,4]*H*H<1.3 and st[i,2]*H<1.4 and st[i,3]*H<1.4: m[lab==i]=1
    if L==pcbnew.F_Cu:
        for x0,y0,x1,y1 in KEEP: m[int((y0-Y0)/H):int((y1-Y0)/H),int((x0-X0)/H):int((x1-X0)/H)]=0
        for f in b.GetFootprints():                                              # dưới và sát linh kiện: đồng đặc
            c=f.GetCourtyard(pcbnew.F_CrtYd).BBox(); x0,y0,x1,y1=[int((v/mm-o)/H) for v,o in((c.GetLeft(),100+X0),(c.GetTop(),60+Y0),(c.GetRight(),100+X0),(c.GetBottom(),60+Y0))]; m[max(0,y0):max(0,y1),max(0,x0):max(0,x1)]=0
    m=cv2.erode(m,el(.35)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,el(R/2-.35))    # chừa viền đặc 0,35 mm
    cs,hi=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); k=0
    for i,c in enumerate(cs):
        if hi[0][i][3]>=0 or cv2.contourArea(c)*H*H<R*R*1.3: continue
        q=pcbnew.ZONE(b); q.SetLayer(L); q.SetNet(b.FindNet('GND')); q.SetZoneName('LUOI_%s_%d'%('TREN' if L==pcbnew.F_Cu else 'DUOI',k)); o=q.Outline()
        def ring(c,hole):
            p=cv2.approxPolyDP(c,2,True)[:,0]
            if len(p)<3: return
            (o.NewHole if hole else o.NewOutline)()
            for x,y in p: v=V(x*H+X0,y*H+Y0); (o.Append(v.x,v.y,-1,o.HoleCount(0)-1) if hole else o.Append(v.x,v.y))
        ring(c,False); j=hi[0][i][2]
        while j>=0: ring(cs[j],True) if cv2.contourArea(cs[j])*H*H>1 else None; j=hi[0][j][0]
        q.SetAssignedPriority(1); q.SetLocalClearance(int(.2*mm)); q.SetMinThickness(int(.2*mm)); q.SetThermalReliefGap(int(.25*mm)); q.SetThermalReliefSpokeWidth(int(.3*mm)); q.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
        q.SetFillMode(pcbnew.ZONE_FILL_MODE_HATCH_PATTERN); q.SetHatchThickness(int(w*mm)); q.SetHatchGap(int(g*mm)); q.SetHatchOrientation(pcbnew.EDA_ANGLE(45,pcbnew.DEGREES_T)); q.SetHatchSmoothingLevel(0); b.Add(q); k+=1
    print(z.GetZoneName(),'mang luoi',k,'| phan mat dong dan luoi %.0f %%'%(100*m.sum()/full))
pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(dst,b)
