import pcbnew,sys,os
from pcbnew import VECTOR2I,FromMM
S='/tmp/claude-1000/s/685193980933/scratchpad/'; P='/home/neifui/Desktop/jetson/pcb/fc_core_h743/'
sys.argv=['x',S+'new.net']; exec(open(S+'net.py').read())
OX,OY,W,H=100,60,77,55; Y0=-8   # mép trên ở y=-8 để giữ nguyên toạ độ cụm lõi v0.3
V=lambda x,y: VECTOR2I(FromMM(OX+x),FromMM(OY+y))
PL={ # ref:(x,y,rot)
'J1':(3.65,26.75,-90),'J2':(3.2,11.9,-90),'J3':(13.6,43.8,0),
'F1':(10.25,20.6,90),'D1':(13,20.6,-90),'C1':(15.3,20.0,-90),'R1':(11.2,25.0,0),'R2':(11.2,28.7,0),'U2':(15.5,26.75,0),
'D2':(9.6,11.4,-90),'C2':(11.7,10.8,-90),'R5':(13.5,10.5,-90),
'U3':(18,19.35,0),'U4':(18,10.3,0),'C5':(22.5,14.6,0),
'R8':(22.9,17.4,0),'R9':(22.9,18.5,180),'R3':(22.6,23.8,0),'R4':(22.6,24.9,180),
'U5':(25.5,8,180),'C7':(25.5,4.9,0),'L1':(30.2,7.05,0),'C8':(34.2,8.0,-90),'C9':(36.6,8.0,-90),'R10':(25.4,10.6,180),'R11':(23.2,10.6,180),
'U1':(33,23,180),
'C14':(26.6,13.2,90),'C21':(28.3,12.62,90),'C3':(35.1,13.2,90),'C4':(36.2,13.2,90),'C6':(37.3,13.2,90),'C11':(38.9,13.2,90),
'R6':(35.1,11.1,-90),'R7':(36.2,11.1,-90),
'C12':(43.1,24.6,0),'C10':(43.1,26.5,0),'Y1':(46.5,23.25,0),'C23':(45.88,25.9,0),'C24':(48.1,20.7,0),'C25':(43.1,21.7,0),
'C20':(44.0,19.4,0),'C18':(44.0,18.3,0),'C19':(44.0,17.2,0),'C17':(44.0,16.1,0),'FB1':(44.35,14.7,180),
'C22':(22.6,28.3,180),'C13':(23.2,29.8,180),'C15':(39.2,32.75,-90),'C16':(41.0,33.4,-90),
'SW1':(12.4,32.75,0),'SW2':(12.4,37.1,0),'R13':(22.9,31.2,180),'R14':(22.9,32.4,180),
'D3':(16.8,36.6,90),'R12':(16.8,33.7,-90),'D4':(18.7,36.6,90),'R15':(18.7,33.7,-90),'D5':(20.6,36.6,90),'R16':(20.6,33.7,-90),
'U7':(45.5,9.0,0),'C26':(42.4,8.05,180),'C27':(48.6,8.05,0),'U6':(51,13.5,0),'C28':(50.5,16.4,-90),'C29':(54.0,14.25,0),'R17':(52.7,10.9,180),
'U8':(54,22,-90),'C30':(57.5,21.3,0),'C31':(50.7,22.5,180),'R18':(51.5,18.3,0),'R19':(57.4,23.8,180),
'U9':(49.5,33,90),'C32':(50.7,29.95,0),'C33':(49.25,36.0,-90),'U10':(56,33,0),'C34':(55.5,30.65,90),'C35':(53.5,32.75,180),'R20':(45.2,32.0,0),'R21':(45.2,33.2,0),
'H1':(4,-4,0),'H2':(73,-4,0),'H3':(4,43,0),'H4':(73,43,0),
# hàng trên: chân 1 nằm bên phải
'J11':(12.7,-4.8,180),'J5':(25.7,-4.8,180),'J4':(41.0,-4.8,180),'J7':(53.9,-4.8,180),'J12':(64.2,-4.8,180),
# hàng dưới: chân 1 nằm bên trái
'J10':(26.3,43.8,0),'J8':(37.6,43.8,0),'J9':(48.9,43.8,0),'J6':(61.6,43.8,0),
# cạnh phải
'J13':(73.8,5.3,90),'J14':(73.8,15.2,90),'J15':(70.4,27.7,-90),
'U11':(62.6,4.2,0),'C40':(57.6,5.3,0),'C41':(63.6,7.9,0),'R30':(66.9,8.0,0),
'U12':(62.6,14.2,0),'C42':(63.6,10.5,0),'C43':(63.6,17.9,0),'R31':(66.9,18.0,0),
'C44':(61.7,28.0,90),'C45':(61.6,25.95,0),'R32':(61.2,24.9,180),'R36':(61.2,23.7,180),'R35':(61.2,22.5,180),'R33':(61.2,31.2,180),'R34':(61.2,32.4,180),
'F2':(21.6,1.9,180),'C39':(17.3,1.9,180),
'R26':(47.4,2.8,90),'R27':(48.5,2.8,-90),'C36':(49.6,2.8,-90),
'R28':(47.0,15.6,180),'C37':(47.0,16.7,0),'C38':(47.0,17.8,0),'R29':(47.0,18.9,180),
'R22':(67.0,36.6,0),'R23':(67.0,37.7,0),'R24':(57.4,2.6,0),'R25':(57.4,3.8,0)}
def build():
    out=os.environ.get('PCBOUT',P+'fc_core_h743.kicad_pcb')
    if os.path.exists(out): os.remove(out)
    b=pcbnew.NewBoard(out); b.SetCopperLayerCount(4)
    ds=b.GetDesignSettings(); ds.SetAuxOrigin(V(0,Y0+H)); ds.SetGridOrigin(V(0,Y0))
    b.SetLayerName(pcbnew.In1_Cu,'In1.Cu')
    b.SetLayerType(pcbnew.In1_Cu,pcbnew.LT_POWER); b.SetLayerType(pcbnew.In2_Cu,pcbnew.LT_POWER)
    N={}
    for n in nets:
        ni=pcbnew.NETINFO_ITEM(b,n); b.Add(ni); N[n]=ni
    raw=parse(open(S+'new.net').read()); C={g(c,'ref')[0][1]:c for c in g(g(raw,'components')[0],'comp')}
    padnet={(r,p):k for k,v in nets.items() for r,p,_ in v}
    miss=set(C)-set(PL); assert not miss,miss
    fps={}
    for r,c in C.items():
        l,n=g(c,'footprint')[0][1].split(':')
        path=P+'libs/fc_core.pretty' if l=='fc_core' else '/usr/share/kicad/footprints/'+l+'.pretty'
        f=pcbnew.FootprintLoad(path,n); f.SetFPID(pcbnew.LIB_ID(l,n))
        f.SetReference(r); f.SetValue(g(c,'value')[0][1]); x,y,a=PL[r]
        f.SetPath(pcbnew.KIID_PATH('/'+g(c,'tstamps')[0][1])); f.SetSheetname('Root'); f.SetSheetfile('fc_core_h743.kicad_sch')
        for ff in g((g(c,'fields') or [[]])[0],'field'):
            nm=ff[1][1]; 
            if nm=='Datasheet': f.SetField(nm,ff[2] if len(ff)>2 else '')
            if nm=='Description': f.SetField(nm,ff[2] if len(ff)>2 else ''); f.GetField(nm).SetVisible(False)
            if nm in('LCSC',) and len(ff)>2: 
                f.SetField(nm,ff[2]); f.GetField(nm).SetVisible(False)
        b.Add(f); f.SetPosition(V(x,y)); f.SetOrientationDegrees(a)
        for p in f.Pads():
            k=padnet.get((r,p.GetNumber()))
            if k: p.SetNet(N[k])
        dsf=f.GetField('Datasheet'); dsf and dsf.SetVisible(False)
        f.Value().SetVisible(False); fps[r]=f
    D3='${KICAD10_3DMODEL_DIR}/'
    def mdl(r,m,ox=0,oy=0,rz=0):
        q=fps[r].Models(); q.clear(); x=pcbnew.FP_3DMODEL(); x.m_Filename=D3+m; x.m_Offset=pcbnew.VECTOR3D(ox,oy,0); x.m_Rotation=pcbnew.VECTOR3D(0,0,rz); q.push_back(x)
    mdl('J1','Connector_USB.3dshapes/USB_C_Receptacle_GCT_USB4105-xx-A_16P_TopMnt_Horizontal.step')
    mdl('L1','Inductor_SMD.3dshapes/L_Cenker_CKCS3015.step')
    mdl('U9','Package_LGA.3dshapes/LGA-16_3x3mm_P0.5mm.step'); mdl('U10','Package_LGA.3dshapes/ST_HLGA-10_2x2mm_P0.5mm_LayoutBorder3x2y.step')
    # viền bo bo góc 3 mm
    R=3
    def seg(a,c):
        s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_SEGMENT); s.SetStart(V(a[0],a[1]+Y0)); s.SetEnd(V(c[0],c[1]+Y0)); s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(FromMM(.1)); b.Add(s)
    def arc(a,m,c):
        s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_ARC); s.SetArcGeometry(*[V(q[0],q[1]+Y0) for q in(a,m,c)]); s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(FromMM(.1)); b.Add(s)
    k=R*(1-2**-.5)
    seg((R,0),(W-R,0)); seg((W,R),(W,H-R)); seg((W-R,H),(R,H)); seg((0,H-R),(0,R))
    arc((0,R),(k,k),(R,0)); arc((W-R,0),(W-k,k),(W,R)); arc((W,H-R),(W-k,H-k),(W-R,H)); arc((R,H),(k,H-k),(0,H-R))
    return b,N,fps
if __name__=='__main__':
    b,N,f=build(); pcbnew.SaveBoard(P+'fc_core_h743.kicad_pcb',b)
    import itertools
    cy={r:x.GetCourtyard(pcbnew.F_CrtYd) for r,x in f.items()}
    for a,c in itertools.combinations(cy,2):
        q=pcbnew.SHAPE_POLY_SET(cy[a]); q.BooleanIntersection(cy[c])
        if q.Area()>0: print('OVERLAP',a,c,q.Area()/1e12)
