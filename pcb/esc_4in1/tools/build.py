#!/usr/bin/python3
"""Run from pcb/esc_4in1. Rebuilds selected project, overwriting manual edits."""
import sys,uuid,json,os,csv,math,copy,re
from pathlib import Path
import pcbnew as pcb
import design as d
sys.path.insert(0,'../fc_core_h743/tools')
from sx import Q, dump, sym, kids, pins
name=sys.argv[1]
assert name in ('esc','power')
getattr(d,name)()
path=Path(name)
base=path/name
parts=d.parts
def uid(key): return str(uuid.uuid5(uuid.NAMESPACE_URL,'stack.v01/'+name+'/'+key))
root=uid('sheet')
def number(v):return f'{v:.5f}'.rstrip('0').rstrip('.') or '0'
def write(ext,s):base.with_suffix('.'+ext).write_text(s+'\n')
def custom():
    lib=path/'Stack.pretty'
    lib.mkdir(exist_ok=True)
    def make(n,pads,paste=False):
        t=['footprint',Q(n),['version',20241229],['generator',Q('pcbnew')],['layer',Q('F.Cu')],['attr','smd']]
        for k,x,y,w,h in pads:
            t.append(['pad',Q(str(k)),'smd','rect',['at',number(x),number(y)],['size',w,h],['layers',Q('F.Cu'),Q('F.Mask')]+([Q('F.Paste')] if paste else [])])
        (lib/(n+'.kicad_mod')).write_text(dump(t))
    for n,w,h in [('Power',7,5.4),('Phase',6.3,4.6),('Out',3.2,4.8)]:
        make(n,[(1,0,0,w,h)])
    for count in (2,6):make('Pogo'+str(count),[(k+1,(k-(count-1)/2)*1.5,0,1,1.25) for k in range(count)])
    make('Shunt',[(1,-5.4,0,5.2,8.75),(2,5.4,0,5.2,8.75)],True)
    make('Bulk',[(1,-2.5,0,3.4,4),(2,2.5,0,3.4,4)])
    # TI RJR0014A board layout, split the L pads at the inside corner
    pads=[(2,-1.85,-.525,.7,.25),(3,-1.85,0,.7,.3),(4,-1.85,.525,.7,.25),(10,1,0,2.4,.4)]
    for a,sign in [(1,-1),(5,1)]:
        pads.extend([(a,-1.85,1.15*sign,.7,.4),(a,-1.675,1.65*sign,.35,.6),
                     (a+1 if sign>0 else 14,-1.125,1.6*sign,.25,.7),
                     (a+2 if sign>0 else 13,-.625,1.6*sign,.25,.7),
                     (a+3 if sign>0 else 12,.45,1.45*sign,.4,1),
                     (a+4 if sign>0 else 11,1.6,1.45*sign,.4,1),
                     (a+4 if sign>0 else 11,2,1.15*sign,.4,.4)])
    make('RJR0014A',pads,True)
    (path/'fp-lib-table').write_text('(fp_lib_table (version 7) (lib (name "Stack")(type "KiCad")(uri "${KIPRJMOD}/Stack.pretty")(options "")(descr "Stack land patterns")))\n')
    (path/'sym-lib-table').write_text('(sym_lib_table (version 7) (lib (name "Stack")(type "KiCad")(uri "${KIPRJMOD}/Stack.kicad_sym")(options "")(descr "Stack parts")))\n')

def effects(sz,just='',bold=False):
    return ['effects',['font',['size',sz,sz]]+([['bold','yes']] if bold else [])]+([['justify',*just.split()]] if just else [])
def prop(k,v,x,y,hidden=False,sz=1.1):
    return ['property',Q(k),Q(v),['at',number(x),number(y),0]]+([['hide','yes']] if hidden else [])+[effects(sz)]
def graphic(x,y,w,h,fill='none'):
    return ['rectangle',['start',number(x),number(y)],['end',number(x+w),number(y+h)],['stroke',['width',.22],['type','default']],['fill',['type',fill]]]
def block(p):
    typ=p.ref[0]
    if typ in 'RCL' and not p.ref.startswith('TP'):
        return sym('Device',typ)
    if typ=='D':return sym('Device','D_Schottky' if p.name=='BAT54WS' else 'D_TVS')
    if typ=='H':return sym('Mechanical','MountingHole')
    n=re.sub(r'[^A-Za-z0-9_]','_',p.name.replace('+','PLUS').replace('-','MINUS'))
    w=7.62
    rows=math.ceil(len(p.pins)/2)
    h=rows*1.27
    body=['symbol',Q(n+'_0_1'),graphic(-w,-h,w*2,h*2,'background')]
    u=['symbol',Q(n+'_1_1')]
    for i,(num,pin) in enumerate(p.names.items()):
        sign=-1 if i<rows else 1
        y=(rows-1-2*(i%rows))*1.27
        t='passive'
        if typ=='U':
            if pin in ('OUT','SW','DVDD','GHA','GLA','GHB','GLB','GHC','GLC','GATE','VCP','VCAP'):t='output'
            if pin in ('nFAULT','RDY','PG'):t='open_collector'
            if pin in ('FB','IN+','IN-','EN','ENABLE','ADDR','BOOT0','SCL','TH','REF','MODE','VDS','IDRIVE') or pin.startswith(('INH','INL')):t='input'
            if pin.startswith(('PA','PB','PF','SDA')):t='bidirectional'
        u.append(['pin',t,'line',['at',number(sign*(w+2.54)),number(y),0 if sign<0 else 180],['length',2.54],['name',Q(pin),effects(.98)],['number',Q(num),effects(.92)]])
    return ['symbol',Q('Stack:'+n),['pin_names',['offset',.6]],['exclude_from_sim','no'],['in_bom','yes'],['on_board','yes'],prop('Reference',typ,0,h+3),prop('Value',p.name,0,h+1.5),prop('Footprint',p.fp,0,0,True),prop('Datasheet','',0,0,True),body,u]
def schematic():
    items=[]; libs={}; cache={}
    sections={}
    for p in parts.values():sections.setdefault(p.section,[]).append(p)
    def note(s,x,y,size=1.5):
        items.append(['text',Q(s),['exclude_from_sim','no'],['at',number(x),number(y),0],effects(size,'left top',True),['uuid',Q(uid(s+str(x)))]])
    def put(p,x,y):
        key=(p.ref[0],p.name if p.ref[0] not in "RCL" else None)
        if key not in cache:cache[key]=block(p)
        k=cache[key]
        lib=k[1]
        libs[lib]=k
        pp=pins(k)
        assert set(pp)==set(p.pins),(p,pp)
        rot=90 if p.ref[0] in 'RCL' else 0
        body=1.27*math.ceil(len(pp)/2) if lib.startswith('Stack:') else 1.5
        inst=['symbol',['lib_id',lib],['at',number(x),number(y),rot],['unit',1],['exclude_from_sim','no'],['in_bom','no' if p.ref.startswith('H') else 'yes'],['on_board','yes'],['dnp','no'],['uuid',Q(uid(p.ref))]]
        inst+=[prop('Reference',p.ref,x,y-body-3.1),prop('Value',p.name,x,y-body-1.45,False,1.0),prop('Footprint',p.fp,x,y,True),prop('Datasheet','',x,y,True)]
        for num,(dx,dy,angle,_,__) in pp.items():
            inst.append(['pin',Q(num),['uuid',Q(uid(p.ref+'/'+num))]])
            if rot:dx,dy=-dy,dx
            px,py=x+dx,y-dy
            k=p.pins[num]
            a=Q(uid(p.ref+'@'+num))
            if k is None:items.append(['no_connect',['at',number(px),number(py)],['uuid',a]])
            else:
                left=dx<0
                items.append(['label',Q(k),['at',number(px),number(py),180 if left else 0],effects(1.05,('right' if left else 'left')+' bottom'),['uuid',a]])
        inst.append(['instances',['project',Q(name),['path',Q('/'+root),['reference',Q(p.ref)],['unit',1]]]])
        items.append(inst)
    # Common rail and connector strip, then a column for each motor.
    cols=4 if name=='esc' else 3
    W=203.2
    yy=[30.48]*cols
    note('MACHIMITO    /    '+('QUAD  •  AM32    /    4S' if name=='esc' else 'POWER    /    DUAL 4S    •    2 × 5 V    /    MONITOR'),13,12,3.8)
    note('R0.1     /     ENGINEERING PROTOTYPE     •     NOT RELEASED FOR MANUFACTURE',13,21,1.7)
    for idx,(s,group) in enumerate(sections.items()):
        if name=='esc':
            c=max(0,int(s[0])-1) if idx>=3 else idx
            if idx==3:yy=[max(yy)]*cols
        else:c=yy.index(min(yy))
        x=12.7+c*W
        y=yy[c]
        note(s,x+3,y+2,2.05)
        h=y+7.62
        for a in range(0,len(group),4):
            row=group[a:a+4]
            sizes=[max(2,math.ceil(len(p.pins)/2)) for p in row]
            rows=max(sizes)
            for i,p in enumerate(row):put(p,x+25.4+i*50.8,h+5.08+rows*1.27)
            h+=rows*2.54+7.62
        items.append(graphic(x,y,W-1.27,h-y+1.27)+[['uuid',Q(uid(s))]])
        yy[c]=h+2.54
    title='AM32   /   '+name.upper()+'   •   4S   /   engineering sample'
    doc=['kicad_sch',['version',20250114],['generator',Q('eeschema')],['uuid',Q(root)],['paper',Q('User'),number(cols*W+25.4),number(max(yy)+48)],['title_block',['title',Q(title)],['rev',Q('0.1')]],['lib_symbols',*libs.values()],*items,['sheet_instances',['path',Q('/'),['page',Q('1')]]],['embedded_fonts','no']]
    write('kicad_sch',dump(doc))
    export=[]
    for k,s in libs.items():
        if k.startswith('Stack:'):
            cp=copy.deepcopy(s);cp[1]=Q(k[6:]);export.append(cp)
    (path/'Stack.kicad_sym').write_text(dump(['kicad_symbol_lib',['version',20241209],['generator',Q('kicad_symbol_editor')],*export])+'\n')
    with (path/'BOM.csv').open('w') as fh:
        w=csv.writer(fh);w.writerow(['Quantity','References','Value','Footprint','Order / alternative identifier'])
        groups={}
        for p in parts.values():groups.setdefault((p.name,p.fp,p.order),[]).append(p.ref)
        for key,refs in groups.items():w.writerow([len(refs),' '.join(refs),*key])

def project():
    src=json.load(open('../fc_core_h743/fc_core_h743.kicad_pro'))
    src['meta']['filename']=name+'.kicad_pro'
    src['sheets']=[[root,'Root']]
    cl=src['net_settings']['classes'][0]
    cl.update(clearance=.125,track_width=.18,via_diameter=.5,via_drill=.25)
    src['net_settings'].update(classes=[cl],netclass_patterns=[])
    ds=src['board']['design_settings']
    ds['rules'].update(min_clearance=.125,min_track_width=.125,min_via_diameter=.4,min_via_annular_ring=.1)
    ds['drc_exclusions']=[]
    write('kicad_pro',json.dumps(src,indent=2))
F,B=pcb.F_Cu,pcb.B_Cu
mm=pcb.ToMM
um=pcb.FromMM
def v(x,y):return pcb.VECTOR2I(um(100+x),um(52+y))
def vec(x,y):return pcb.VECTOR2I(um(x),um(y))
def xy(p):return round(mm(p.x)-100,5),round(mm(p.y)-52,5)
def board():
    board=pcb.BOARD()
    board.SetCopperLayerCount(8 if name=='esc' else 6)
    board.GetDesignSettings().SetGridOrigin(v(0,0))
    board.GetDesignSettings().SetAuxOrigin(v(0,55))
    nets={}
    for n in sorted(set(k for p in parts.values() for k in p.pins.values() if k)):
        nets[n]=pcb.NETINFO_ITEM(board,'/'+n);board.Add(nets[n])
    fps={}
    for ref,p in parts.items():
        l,n=p.fp.split(':')
        lp=path/'Stack.pretty' if l=='Stack' else Path('/usr/share/kicad/footprints')/(l+'.pretty')
        fp=pcb.FootprintLoad(str(lp.absolute()),n)
        assert fp,p.fp
        fp.SetFPID(pcb.LIB_ID(l,n))
        fp.SetReference(ref);fp.SetValue(p.name)
        fp.Reference().SetVisible(False);fp.Value().SetVisible(False)
        fp.SetPath(pcb.KIID_PATH('/'+uid(ref)))
        fp.SetSheetname('Root');fp.SetSheetfile(name+'.kicad_sch')
        x,y,angle,side=p.pos
        board.Add(fp);fp.SetPosition(v(x,y))
        if side=='B':fp.Flip(v(x,y),pcb.FLIP_DIRECTION_LEFT_RIGHT)
        fp.Rotate(v(x,y),pcb.EDA_ANGLE(angle,pcb.DEGREES_T))
        assert {pad.GetNumber() for pad in fp.Pads() if pad.GetNumber()}==set(p.pins),p
        for pad in fp.Pads():
            net=p.pins.get(pad.GetNumber())
            if net:pad.SetNet(nets[net])
            if net is None and pad.GetNumber():
                a='unconnected-('+ref+'-'+(p.names[pad.GetNumber()]+'-' if p.names[pad.GetNumber()]!='~' else '')+'Pad'+pad.GetNumber()+')'
                nets[a]=pcb.NETINFO_ITEM(board,a);board.Add(nets[a]);pad.SetNet(nets[a])
        fps[ref]=fp
    for pts in [[(3,0),(74,0)],[(77,3),(77,52)],[(74,55),(3,55)],[(0,52),(0,3)],[(0,3),(.87868,.87868),(3,0)],[(74,0),(76.12132,.87868),(77,3)],[(77,52),(76.12132,54.12132),(74,55)],[(3,55),(.87868,54.12132),(0,52)]]:
        s=pcb.PCB_SHAPE(board,pcb.SHAPE_T_ARC if len(pts)==3 else pcb.SHAPE_T_SEGMENT)
        if len(pts)==3:s.SetArcGeometry(*[v(*p) for p in pts])
        else:s.SetStart(v(*pts[0]));s.SetEnd(v(*pts[1]))
        s.SetLayer(pcb.Edge_Cuts);s.SetWidth(um(.1));board.Add(s)
    return board,nets,fps
if __name__=='__main__':
    custom();project();schematic()
    brd,nets,fps=board()
    if 'route' in sys.argv:
        from layout import layout
        layout(brd,nets,fps,name)
    from finish import finish
    finish(brd,fps)
    pcb.SaveBoard(str(base.with_suffix('.kicad_pcb').absolute()),brd)
