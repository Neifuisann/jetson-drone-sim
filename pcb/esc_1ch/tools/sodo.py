"""Sinh dự án KiCad, thư viện ký hiệu và sơ đồ nguyên lý từ mach.py. Chạy trong tools/."""
import sys,uuid,json,math,copy,re,os
H=os.path.dirname(os.path.abspath(__file__)); R=H+'/../'
sys.path.insert(0,H+'/../../fc_core_h743/tools')
from sx import Q,dump,sym,pins
import mach
NAME='esc_1ch'
def uid(k): return str(uuid.uuid5(uuid.NAMESPACE_URL,'machimito.esc1ch/'+k))
root=uid('sheet'); num=lambda v:f'{v:.4f}'.rstrip('0').rstrip('.') or '0'
def eff(s,j='',b=False): return ['effects',['font',['size',s,s]]+([['bold','yes']] if b else [])]+([['justify',*j.split()]] if j else [])
def prop(k,v,x,y,hid=False,s=1.1,a=0): return ['property',Q(k),Q(v),['at',num(x),num(y),a]]+([['hide','yes']] if hid else [])+[eff(s)]
def rect(x,y,w,h,f='none'): return ['rectangle',['start',num(x),num(y)],['end',num(x+w),num(y+h)],['stroke',['width',.2],['type','default']],['fill',['type',f]]]
def block(p):
    k=p.ref[0]
    if k in 'RC' and len(p.pins)==2: return sym('Device',k)
    if k=='D': return sym('Device','D_Schottky' if 'BAT54' in p.name else 'D_Zener' if 'BZT' in p.name or 'SMBJ' in p.name else 'D')
    n=re.sub(r'[^A-Za-z0-9_]','_',(p.name if k!='J' else 'J_'+p.name).replace('+','P').replace('-','N')); rows=math.ceil(len(p.pins)/2); w,h=7.62,rows*1.27
    u=['symbol',Q(n+'_1_1')]
    for i,(q,nm) in enumerate(p.names.items()):
        s=-1 if i<rows else 1
        u.append(['pin','passive','line',['at',num(s*(w+2.54)),num((rows-1-2*(i%rows))*1.27),0 if s<0 else 180],['length',2.54],['name',Q(nm),eff(.98)],['number',Q(q),eff(.92)]])
    return ['symbol',Q('esc:'+n),['pin_names',['offset',.6]],['exclude_from_sim','no'],['in_bom','yes'],['on_board','yes'],prop('Reference',k,0,h+3),prop('Value',p.name,0,h+1.5),prop('Footprint',p.fp,0,0,True),prop('Datasheet','',0,0,True),['symbol',Q(n+'_0_1'),rect(-w,-h,2*w,2*h,'background')],u]
def schematic(P):
    it=[];libs={};cache={};S={}
    for p in P.values(): S.setdefault(p.sec,[]).append(p)
    def note(s,x,y,z=1.5): it.append(['text',Q(s),['exclude_from_sim','no'],['at',num(x),num(y),0],eff(z,'left top',True),['uuid',Q(uid(s+str((x,y))))]])
    def put(p,x,y):
        key=(p.ref[0],p.name,p.names.get('1') if p.ref[0]=='J' else ''); k=cache.setdefault(key,block(p)); lib=k[1].strip('"') if isinstance(k[1],str) else k[1]; libs[lib]=k; pp=pins(k)
        assert set(pp)==set(p.pins),(p,pp)
        r=90 if p.ref[0] in 'RC' and len(p.pins)==2 else 0; b=1.27*math.ceil(len(pp)/2) if lib.startswith('esc:') else 1.5
        o=['symbol',['lib_id',Q(lib)],['at',num(x),num(y),r],['unit',1],['exclude_from_sim','no'],['in_bom','yes'],['on_board','yes'],['dnp','no'],['uuid',Q(uid(p.ref))],prop('Reference',p.ref,x,y-b-3.1,a=r),prop('Value',p.name,x,y-b-1.45,False,1.,r),prop('Footprint',p.fp,x,y,True),prop('Datasheet','',x,y,True),prop('LCSC',p.lcsc,x,y,True),prop('Ban_han','ESC (mặt trên)' if p.side=='F' else 'Chia nguồn (mặt dưới)',x,y,True)]
        for q,(dx,dy,*_) in pp.items():
            o.append(['pin',Q(q),['uuid',Q(uid(p.ref+'/'+q))]])
            if r: dx,dy=-dy,dx
            px,py=x+dx,y-dy; n=p.pins[q]; a=Q(uid(p.ref+'@'+q))
            if n is None: it.append(['no_connect',['at',num(px),num(py)],['uuid',a]])
            else: it.append(['label',Q(n),['at',num(px),num(py),180 if dx<0 else 0],eff(1.05,('right' if dx<0 else 'left')+' bottom'),['uuid',a]])
        o.append(['instances',['project',Q(NAME),['path',Q('/'+root),['reference',Q(p.ref)],['unit',1]]]]); it.append(o)
    CW=203.2; yy=[30.48,30.48]
    note('MACHIMITO  ESC 1 kênh  •  70 A đỉnh  •  4S  •  AM32',14,14,3.2); note('Năm bo giống nhau.  Cột trái: hàn mặt trên = ESC.   Cột phải, khung 6 và 7: hàn mặt dưới = bo chia nguồn.',14,22,1.8)
    for s,g in S.items():
        c=0 if s[0] in '124' else 1; x=12.7+c*CW; y=yy[c]; note(s,x+3,y+2,2.05); h=y+7.62
        for a in range(0,len(g),4):
            row=g[a:a+4]; rows=max(2,max(math.ceil(len(p.pins)/2) if p.ref[0] in 'QUJ' or len(p.pins)>2 else 2 for p in row))
            for i,p in enumerate(row): put(p,x+25.4+i*48.26,h+5.08+rows*1.27)
            h+=rows*2.54+7.62
        it.append(rect(x,y,CW-1.27,h-y+1.27)+[['uuid',Q(uid(s))]]); yy[c]=h+2.54
    q=lambda k:k if k.startswith('"') else Q(k)
    doc=['kicad_sch',['version',20250114],['generator',Q('eeschema')],['uuid',Q(root)],['paper',Q('User'),num(2*CW+25.4),num(max(yy)+40)],['title_block',['title',Q('Machimito ESC 1 kênh / bo chia nguồn')],['rev',Q('0.1')]],['lib_symbols',*libs.values()],*it,['sheet_instances',['path',Q('/'),['page',Q('1')]]],['embedded_fonts','no']]
    open(R+NAME+'.kicad_sch','w').write(dump(doc)+'\n'); ex=[]
    for k,s in libs.items():
        if k.startswith('esc:'): t=copy.deepcopy(s); t[1]=Q(k[4:]); ex.append(t)
    open(R+'libs/esc.kicad_sym','w').write(dump(['kicad_symbol_lib',['version',20241209],['generator',Q('kicad_symbol_editor')],*ex])+'\n')
def project():
    s=json.load(open(R+'../fc_core_h743/fc_core_h743.kicad_pro')); s['meta']['filename']=NAME+'.kicad_pro'; s['sheets']=[[root,'Root']]; c=s['net_settings']['classes'][0]
    c.update(clearance=.127,track_width=.18,via_diameter=.5,via_drill=.3); s['net_settings'].update(classes=[c],netclass_patterns=[]); d=s['board']['design_settings']
    d['rules'].update(min_clearance=.127,min_track_width=.127,min_via_diameter=.5,min_via_annular_ring=.1,min_through_hole_diameter=.3,min_copper_edge_clearance=.25,min_resolved_spokes=1,min_text_height=.75); d['rule_severities']['lib_footprint_mismatch']='ignore'  # đã bỏ nét lụa thừa trong footprint; d['drc_exclusions']=[]
    json.dump(s,open(R+NAME+'.kicad_pro','w'),indent=2)
    open(R+'fp-lib-table','w').write('(fp_lib_table (version 7) (lib (name "esc")(type "KiCad")(uri "${KIPRJMOD}/libs/esc.pretty")(options "")(descr "")))\n')
    open(R+'sym-lib-table','w').write('(sym_lib_table (version 7) (lib (name "esc")(type "KiCad")(uri "${KIPRJMOD}/libs/esc.kicad_sym")(options "")(descr "")))\n')
def parts():
    d=json.load(open(H+'/vitri.json')); P=mach.make(d['rows'],d['chan'])
    for r,q in d['pos'].items(): P[r].pos=tuple(q)
    return P
if __name__=='__main__':
    P=parts(); project(); schematic(P); print(len(P),'linh kiện')
