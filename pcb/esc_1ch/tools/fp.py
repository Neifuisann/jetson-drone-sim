# footprint riêng: pad hàn dây, cụm nạp SWD, shunt 3920
import os,mach
D=os.path.dirname(os.path.abspath(__file__))+'/../libs/esc.pretty/'
def w(n,pads,extra=''):
    o='(footprint "%s" (version 20241229) (generator "pcbnew") (layer "F.Cu") (attr smd)\n'%n
    for k,x,y,a,b,paste in pads: o+='  (pad "%s" smd roundrect (at %g %g) (size %g %g) (layers "F.Cu" "F.Mask"%s) (roundrect_rratio %.3f))\n'%(k,x,y,a,b,' "F.Paste"' if paste else '',min(.25,(1.2 if min(a,b)>4 else .3)/min(a,b)) if min(a,b)>1 else .25)
    open(D+n+'.kicad_mod','w').write(o+extra+')\n')
R=lambda l,x,y,t:'  (fp_rect (start %g %g) (end %g %g) (stroke (width %g) (type solid)) (fill no) (layer "%s"))\n'%(-x,-y,x,y,t,l)
for a,b in mach.PADS: w('Pad_%gx%g'%(a,b),[(1,0,0,a,b,0)],R('F.CrtYd',a/2+.1,b/2+.1,.05))
w('SWD4',[(i+1,(i-1.5)*1.5,0,1,1.3,0) for i in range(4)],R('F.CrtYd',2.9,.8,.05))
# shunt đo bốn đầu: pad 3, 4 là góc tách riêng nằm dưới đầu điện trở, chỉ dẫn tín hiệu đo
w('R_3920_Kelvin',[(1,3.81,.525,3.5,4.15,1),(1,4.56,-2.05,2.0,1.1,1),(2,-3.81,.525,3.5,4.15,1),(2,-4.56,-2.05,2.0,1.1,1),(3,2.68,-2.2,1.24,.8,1),(4,-2.68,-2.2,1.24,.8,1)],R('F.CrtYd',5.8,2.85,.05)+R('F.Fab',5,2.6,.1))
