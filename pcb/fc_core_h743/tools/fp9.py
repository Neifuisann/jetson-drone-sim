# v0.9: footprint khe thẻ MiSD-PP-9P-V2 và nút HX 3x4x2-2P, vẽ theo bản vẽ nhà bán (gốc khe thẻ = trục chân 3 x hàng 2 lỗ định vị)
import uuid,sys; O=sys.argv[1]+'/'; u=lambda:'(uuid "%s")'%uuid.uuid5(uuid.NAMESPACE_DNS,str(len(L))+O[-3:]+N)
def line(l,w,*p):
    for a,b in zip(p,p[1:]): L.append('(fp_line (start %.3f %.3f) (end %.3f %.3f) (stroke (width %s) (type solid)) (layer "%s") %s)'%(*a,*b,w,l,u()))
def pad(n,x,y,w,h): L.append('(pad "%s" smd rect (at %.3f %.3f) (size %.3f %.3f) (layers "F.Cu" "F.Mask" "F.Paste") %s)'%(n,x,y,w,h,u()))
def write(desc,tags,ry,model):
    p=lambda k,v,y,l,h='':'(property "%s" "%s" (at 0 %.2f 0) (layer "%s") %s %s (effects (font (size 0.8 0.8) (thickness 0.12))))'%(k,v,y,l,h,u())
    s='(footprint "%s" (version 20241229) (generator "machimito") (layer "F.Cu") (descr "%s") (tags "%s")\n'%(N,desc,tags)+p('Reference','REF**',-ry,'F.SilkS')+'\n'+p('Value',N,ry,'F.Fab')+'\n'+p('Datasheet','',0,'F.Fab','(hide yes)')+'\n'+p('Description','',0,'F.Fab','(hide yes)')+'\n(attr smd)\n'+'\n'.join(L)+'\n'+model+')\n'
    open(O+N+'.kicad_mod','w').write(s)
rect=lambda x0,y0,x1,y1:((x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0))
N='microSD_MiSD-PP-9P-V2'; L=[]
for i in range(9): pad(str(i+1),2.25-1.1*i,-10.5,.7,1.6)
pad('SH',-7.75,-10.05,1.2,1.4); pad('SH',6.85,-10.05,1.6,1.4); pad('SH',-7.75,-.4,1.2,2.2); pad('SH',7.75,-.4,1.2,2.2)
for x in(-4.93,3.05): L.append('(pad "" np_thru_hole circle (at %.2f 0) (size 1 1) (drill 1) (layers "*.Cu" "*.Mask") %s)'%(x,u()))
line('F.Fab',.1,*rect(-7.35,-10.1,7.35,4.5)); line('F.CrtYd',.05,*rect(-8.42,-11.55,8.42,4.55))
line('F.SilkS',.12,(-7.46,-9.1),(-7.46,-1.75)); line('F.SilkS',.12,(-7.46,.95),(-7.46,4.4)); line('F.SilkS',.12,(7.46,-9.1),(7.46,-1.75)); line('F.SilkS',.12,(7.46,.95),(7.46,4.4)); line('F.SilkS',.12,(2.85,-10.2),(5.75,-10.2))
write('microSD push-push 9 chan, MiSD-PP-9P-V2 (thegioiic), chan 9 = cong tac bao co the','microSD push-push',7,'(model "${KICAD10_3DMODEL_DIR}/Connector_Card.3dshapes/microSD_HC_Hirose_DM3AT-SF-PEJM5.step" (offset (xyz -0.525 2.775 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))')
N='SW_HX_3x4x2-2P'; L=[]
pad('1',-2.225,0,1.05,2); pad('2',2.225,0,1.05,2)
line('F.Fab',.1,*rect(-2,-1.5,2,1.5)); L.append('(fp_circle (center 0 0) (end 0.95 0) (stroke (width 0.1) (type solid)) (fill no) (layer "F.Fab") %s)'%u())
line('F.CrtYd',.05,*rect(-3,-1.75,3,1.75)); line('F.SilkS',.12,(-2.1,-1.22),(-2.1,-1.61),(2.1,-1.61),(2.1,-1.22)); line('F.SilkS',.12,(-2.1,1.22),(-2.1,1.61),(2.1,1.61),(2.1,1.22))
write('Nut nhan 3x4x2 mm 2 chan dan, XUNPU TS-1088-AR02016 (LCSC C720477) hoac hanxia HX 3x4x2-2P-1.6N','tact switch',2.4,'(model "${KICAD10_3DMODEL_DIR}/Button_Switch_SMD.3dshapes/SW_SPST_B3U-1000P.step" (offset (xyz 0 0 0)) (scale (xyz 1.25 1.2 1.25)) (rotate (xyz 0 0 0)))')
