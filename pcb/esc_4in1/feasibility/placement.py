#!/usr/bin/python3
"""Local mechanical study only. Run with /usr/bin/python3 feasibility/placement.py.
Uses KiCad 10. Reads both routed boards, makes a temporary unrouted board, runs placement
checks and saves a drawing and measurements. Never writes a manufacturing file.
"""
from pathlib import Path
from collections import Counter
import subprocess, json, re, tempfile, csv
from html import escape
import pcbnew as k

out=Path(__file__).resolve().parent
root=out.parent
def point(x,y):
    return k.VECTOR2I(round((100+x)*1e6),round((52+y)*1e6))
def xy(p):
    return round(p.x/1e6-100,5),round(p.y/1e6-52,5)
def audit(board):
    pads=[p for f in board.GetFootprints() for p in f.Pads() if p.GetNumber() and p.GetAttribute()==k.PAD_ATTRIB_SMD]
    locations=[(p,p.GetBoundingBox(),p.GetLayer()) for p in pads]
    result=Counter()
    for t in board.GetTracks():
        if isinstance(t,k.PCB_VIA):
            result['vias']+=1
            if t.GetViaType()==k.VIATYPE_BLIND: result['blind']+=1
            center=t.GetPosition()
            if any(t.IsOnLayer(l) and box.Contains(center) and p.HitTest(center) for p,box,l in locations):
                result['center_in_smd']+=1
        elif t.GetWidth()<150000:
            result['narrow_segments']+=1
    return result

def move(src,ref,x,y):
    if src=='esc':
        if ref in {'J'+str(i) for i in range(2,11)}: return
        if ref=='J1':return 12,3.2,0
        return x,y+17,0
    if ref.startswith('H') or ref=='J23' or ref in {'J'+str(i) for i in range(5,13)}:return
    if ref in ('J15','J16'):return (52 if ref=='J15' else 23.4),95,0
    if ref in ('J13','J14'):return x,73,0
    if ref in ('D1','D2'):return x,81.5,0
    if ref in ('D3','D4'):return x,80,0
    if ref in ('R1','U3','C7','C8','R2'):return 77-x,79.5-(y-27.5),180
    if ref in ('Q9','U4','U5','C9','C10','C11','C12') or ref in ('R3','R4','R5','R6','R7','R8','R9'):
        return x-2,y+51.35,0
    if ref in ('U1','C1','C2','C3'):return 12-x,95-(y-15.5),180
    if ref in ('U2','C4','C5','C6'):return x,y+55.5,0
    if ref in ('J1','J2','J3','J4') or ref.startswith('Q'): return x,y+56,0
    if ref in ('C52','C53','C54','U9','U10','U11'):return x,y+50,0
    if ref in ('R35','R36','C45','R48','R49','C51'):return x,y+47,0
    if y>40:return x,y+44,0
    return x,y,0

def study(tmp):
    b=k.BOARD()
    b.SetCopperLayerCount(6)
    nets={}
    stats={}
    rows=[]
    for src in ('esc','power'):
        a=k.LoadBoard(str(root/src/(src+'.kicad_pcb')))
        stats[src]=audit(a)
        for f in sorted(a.GetFootprints(), key=lambda f:f.GetReference()):
            ref=f.GetReference()
            target=move(src,ref,*xy(f.GetPosition()))
            if target is None:continue
            x,y,turn=target
            g=k.FOOTPRINT(f)
            g.SetParent(b)
            b.Add(g)
            g.SetPosition(point(x,y))
            if turn:g.Rotate(point(x,y),k.EDA_ANGLE(turn,k.DEGREES_T))
            if src=='power':g.SetReference(re.sub(r'\d+$',lambda m:str(100+int(m[0])),ref))
            for p in g.Pads():
                net=p.GetNetname()
                if not net:continue
                if src=='power' and net not in ('/GND','/BUS','/SCL','/SDA','/CUR'):net='PDB'+net
                if net not in nets:
                    nets[net]=k.NETINFO_ITEM(b,net)
                    b.Add(nets[net])
                p.SetNet(nets[net])
            rows.append([src,ref,f.GetValue(),x,y,'F' if f.GetLayer()==k.F_Cu else 'B',g.GetOrientationDegrees()])
    for start,end in [((0,0),(77,0)),((77,0),(77,99)),((77,99),(0,99)),((0,99),(0,0))]:
        line=k.PCB_SHAPE(b,k.SHAPE_T_SEGMENT)
        line.SetStart(point(*start));line.SetEnd(point(*end))
        line.SetLayer(k.Edge_Cuts);line.SetWidth(50000);b.Add(line)
    assert len(rows)==359 and len(nets)>100, (len(rows),len(nets))
    assert {tuple(row[3:5]) for row in rows if row[1].startswith('H')}=={(4,21),(73,21),(4,68),(73,68)}
    assert '/V3' in nets and 'PDB/V3' in nets
    print(stats)
    proj=json.loads((root/'esc/esc.kicad_pro').read_text())
    proj['meta']['filename']='fit.kicad_pro'
    proj['net_settings']['classes'][0]['clearance']=.15
    proj['board']['design_settings']['rules'].update(min_clearance=.15,min_track_width=.15)
    (tmp/'fit.kicad_pro').write_text(json.dumps(proj))
    (tmp/'fp-lib-table').write_text((root/'esc/fp-lib-table').read_text().replace('${KIPRJMOD}',str(root/'esc')))
    k.SaveBoard(str(tmp/'fit.kicad_pcb'),b)
    subprocess.run(['kicad-cli','pcb','drc','--format','json','-o',str(tmp/'report.json'),str(tmp/'fit.kicad_pcb')],check=True)
    rep=json.loads((tmp/'report.json').read_text())
    print(Counter(t['type'] for t in rep['violations']))
    for t in rep['violations'][:30]:
        print(t['description'],[q['description'] for q in t['items']])
    print('Intentionally unrouted',len(rep['unconnected_items']))
    with (out/'positions.csv').open('w') as fh:
        w=csv.writer(fh)
        w.writerow(['source','reference','value','x_mm','y_mm','side','angle_KiCad_deg'])
        w.writerows(rows)
    return b,rows,stats,rep

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        board,rows,stats,report=study(Path(folder))
