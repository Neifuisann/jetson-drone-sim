"""Front and rear markings. Simplified body models for missing manufacturer STEP files."""
from __main__ import pcb,v,vec,um,parts,path,name
from pathlib import Path

def attach(f,model,description):
    # VRML standard scale for KiCad, 0.1" per model unit
    text=['#VRML V2.0 utf8','# Nominal envelope only. Not for machining.']
    for x,y,z,sx,sy,sz,col in description:
        values=lambda q: ' '.join(f'{i/2.54:.6g}' for i in q)
        text.append('Transform { translation '+values((x,y,z))+' children [ Shape { appearance Appearance { material Material { diffuseColor '+col+' } } geometry Box { size '+values((sx,sy,sz))+' } } ] }')
    (path/model).write_text('\n'.join(text)+'\n')
    shape=pcb.FP_3DMODEL()
    shape.m_Filename='${KIPRJMOD}/'+model
    models=f.Models()
    models.clear()
    models.push_back(shape)

def finish(board,fps):
    metal='.62 .64 .67';dark='.095 .103 .112';dot='.6 .6 .58'
    for r,fp in fps.items():
        if r.startswith('Q'):
            pkg=[(0,0,.55,6.1,5.1,.9,dark),(-2.29,1.9,1.006,.35,.35,.01,dot)]
            for x in (-2.91,2.91):
                for y in (-1.905,-.635,.635,1.905):pkg.append((x,y,.12,.58,.44,.22,metal))
            attach(fp,'TDSON.wrl',pkg)
        if parts[r].fp=='Stack:Shunt':
            attach(fp,'WSLP.wrl',[(0,0,.45,15,7.75,.5,'.46 .28 .16')]+[(x,0,.2,4.0,7.75,.4,metal) for x in (-5.5,5.5)])
        if parts[r].fp=='Stack:RJR0014A':
            attach(fp,'RJR.wrl',[(0,0,.55,4,3.5,.9,dark),(-1.55,1.2,1.005,.26,.26,.01,dot)])
    def title(s,x,y,h=.85,a=0,back=False,bold=False,layer=None):
        t=pcb.PCB_TEXT(board);t.SetText(s)
        t.SetLayer(layer or (pcb.B_SilkS if back else pcb.F_SilkS))
        t.SetTextSize(vec(h*.89,h));t.SetTextThickness(um(max(.13,h*(.19 if bold else .151))))
        t.SetTextAngle(pcb.EDA_ANGLE(a,pcb.DEGREES_T));t.SetMirrored(back)
        t.SetPosition(v(x,y));board.Add(t)
    def line(x,y,u,w,layer=pcb.F_SilkS,width=.16):
        s=pcb.PCB_SHAPE(board,pcb.SHAPE_T_SEGMENT)
        s.SetLayer(layer);s.SetWidth(um(width));s.SetStart(v(x,y));s.SetEnd(v(u,w));board.Add(s)
    def rear(t,x,y,size=.8,a=0):title(t,x,y,size,a,True)
    if name=='esc':
        title('Machimito',38.5,22.6,2.04,bold=True)
        title('A M 3 2    /    4 S',38.5,26,1.04)
        for x in [31,46]:
            line(x,21,x,27)
        title('QUAD    01',38.5,29.6,1.22,bold=True)
        title('ENGINEERING',38.5,33.6,.83)
        title('SAMPLE',38.5,35.2,.83)
        title('ESC1   /   8P',38.5,3.1,1.05)
        title('SENSE   /   4P',38.5,51.7,.95)
        for x in (18,59):
            for y in (3.4,51.6):
                title('-' if x==18 else '+',x-.7,y,.94)
                title('+' if x==18 else '-',x+.7,y,.94)
        for i in range(4):
            for j,l in enumerate('ABC'):
                y=11.5+6.4*(3*(i%2)+j)
                if i>=2:y=55-y
                title(str(i+1)+l,8.67 if i<2 else 68.33,y,.96,90)
            x,y,_,_=parts['J'+str(14+4*i)].pos
            sign=1 if i<2 else -1
            rear('1',x+sign*4.95,y,.8)
            rear('SWD'+str(i+1),x,y-sign*1.48)
        rear('ESC1',38.5,7.13)
        rear('1',34.12,7.13)
        rear('1',40.38,48.1)
        for x in (5,72):
            for y in (17.9,37.1):rear('OFF',x,y,.8,90)
        rear('SWD  1 - 6',38.5,34,1)
        rear('3V  G  D  C  R  B',38.5,36.3,.83)
        rear('SENSE',38.5,47.5)
        for x,y in [(8.5,7.5),(68.5,7.5),(68.5,47.5),(8.5,47.5)]:
            line(x,y,77-x,y,pcb.Dwgs_User,.12)
            line(x,y,x,55-y,pcb.Dwgs_User,.12)
    else:
        title('Machimito',38.5,10.6,1.32,bold=True)
        title('PWR  /  4S',38.5,13,1)
        title('R0.1    EVT',38.5,15,.8)
        for s,x,y in [('4S A+',5,27.2),('4S A-',5,38.3),('4S B+',72,27.8),('4S B-',72,16.7)]:title(s,x,y,1.12,bold=True)
        for x in (13,22,55,64):
            title('ESC',x,47.35,.8)
            title('+',x-4.45,43.5,1.05,bold=True)
            title('-',x-4.45,51.2,1.05,bold=True)
        title('DUMP',38.5,51.3,.86,90)
        title('-',29,51.3,1.2)
        title('+',48,51.3,1.2)
        for x in (26,52):title('+  35V  -',x,20.9,.83)
        title('+ 5VA -',37,7.6,.84)
        title('+5VB',66,.84,.8)
        title('GND',66,14,.8)
        for s,x,y in [('A   4S   0..4',13,40),('B   4S   0..4',64,40),('POWER1',29,7.62),('I2C',44,7.5),('FAN',48,3),('LINK',38.5,47.3)]:
            rear(s,x,y)
        for x in (15.5,66.5):rear('1',x,48,.8)
        rear('1',40.38,48.1)
        rear('1',39.125,6.68)
        rear('1',25.875,7.3)
        rear('1',51.3,6.9)
        rear('CELL   /   4S',38.5,15.8,1.3)
        rear('B-   C1   C2   C3   C4',38.5,18,.84)
        title('1',15.7,5.37,.8)
        title('1',46.7,5.37,.8)
