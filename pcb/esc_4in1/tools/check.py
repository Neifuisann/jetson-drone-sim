#!/usr/bin/python3
"""Regression checks against saved boards, not generator data. Run from pcb/esc_4in1."""
import sys
from pathlib import Path
from collections import Counter
import pcbnew as k
sys.path.insert(0,'firmware')
import monitor as m

def load(name):
    b=k.LoadBoard(f'{name}/{Path(name).name}.kicad_pcb')
    box=b.GetBoardEdgesBoundingBox()
    assert (box.GetWidth(),box.GetHeight())==(77100000,55100000)
    for j,(x,y) in enumerate([(104,56),(173,56),(104,103),(173,103)],1):
        h=b.FindFootprintByReference('H'+str(j))
        assert tuple(h.GetPosition())==(x*1000000,y*1000000)
        p=next(iter(h.Pads()))
        assert p.GetDrillSizeX()==3200000 and p.GetAttribute()==k.PAD_ATTRIB_NPTH
    return b

def pins(board,ref,expected):
    f=board.FindFootprintByReference(ref)
    actual={int(p.GetNumber()):p.GetNetname().lstrip('/') for p in f.Pads() if p.GetNumber().isdigit()}
    actual={i:('NC' if v.startswith('unconnected-') else v) for i,v in actual.items()}
    assert actual==dict(enumerate(expected.split(),1)), (ref,actual,expected)

def board_test():
    fc=load('../fc_core_h743')
    e=load('esc')
    p=load('power')
    for name,b in [('esc',e),('power',p)]:
        drc=Path(name,'drc.rpt').read_text()
        for check in ['DRC violations','unconnected pads','Footprint errors']:
            assert 'Found 0 '+check in drc
        assert 'Errors 0  Warnings 0' in Path(name,'erc.rpt').read_text()
        print(name, b.GetCopperLayerCount(),'layers,',len(b.GetFootprints()),'footprints')
    pins(fc,'J4','VBAT_ESC GND ESC1_CUR ESC_TLM_J M1_J M2_J M3_J M4_J')
    pins(e,'J1','VBAT_S GND CUR TLM M1 M2 M3 M4')
    pins(fc,'J2','PM_5V PM_5V PM_CURRENT PM_VOLTAGE GND GND')
    pins(p,'J21','5A 5A CUR VOL GND GND')
    pins(fc,'J12','5V_PER I2C2_SCL_J I2C2_SDA_J GND')
    pins(p,'J22','NC SCL SDA GND')
    pins(p,'J23','GND CUR SCL SDA')
    pins(e,'J2','GND CUR SCL SDA')
    pins(p,'J24','5B PWM GND TACH')
    for board,start,values in [(p,1,'BATA GND BATB GND '+'GND BUS '*4),
                               (p,15,'BUS BRK 5A GND 5B GND'),(e,3,'BUS GND '*4)]:
        for n,v in enumerate(values.split(),start): pins(board,'J'+str(n),v)
    for i,pack in enumerate('AB'):
        pins(p,'J'+str(25+i),' '.join(pack+str(n) for n in range(5)))
        for j in range(4): pins(p,f'Q{1+i*4+j}',f'BAT{pack} BAT{pack} BAT{pack} OR{pack} SUM')
    pins(p,'Q9','GND GND GND GATE BRK')
    for i in range(4):
        a=f'M{i+1}_'
        pins(e,f'J{14+4*i}',f'V3 GND {a}DIO {a}CLK {a}RST {a}BOOT')
        pins(e,f'TP{i+1}',a+'EN GND')
        for j,phase in enumerate('ABC'):
            net=a+phase
            pins(e,f'J{11+4*i+j}',net)
            q=6*i+2*j+1
            pins(e,f'Q{q}',f'GND GND GND {a}GL{phase} {net}')
            pins(e,f'Q{q+1}',f'{net} {net} {net} {a}GH{phase} BUS')
    assert Counter(f.GetValue() for f in e.GetFootprints() if f.GetReference().startswith('Q'))=={'BSC007N04LS6':24}
    print('PASS FC outline bounds, M3, harnesses, SWD, drive disable, bridge and OR polarity')

class FakeBus:
    def write_i2c_block_data(self,addr,reg,data):
        assert reg==1
        self.cfg=data
    def read_i2c_block_data(self,addr,reg,size):
        assert size==2
        if addr>=0x4c:
            if addr==0x4f: raise OSError('disconnected')
            return list(int((addr-0x4d)*10*256).to_bytes(2,'big',signed=True))
        if reg: return self.cfg
        ch=(self.cfg[0]>>4)&3
        voltage={0x48:[4.04,8.18,12.27,16.37],0x49:[0]*4,0x4a:[-.06,0,16.32,0]}[addr][ch]
        small=addr==0x4a and ch<2
        assert (self.cfg[0]&0xe)==(10 if small else 2)
        top=100000 if addr==0x4a and not small else 102200
        current=voltage/top+(3.3/330000 if small else 0)
        u=current/(1/top+1/15000+(1/330000 if small else 0))
        return list(round(u*32768/(.256 if small else 4.096)).to_bytes(2,'big',signed=True))

def sensor_test():
    r=m.sample(FakeBus(),3.3,{})
    assert r['A']['valid'] and not r['B']['valid'], r
    assert max(abs(a-b) for a,b in zip(r['A']['cell_V'],[4.1,4.14,4.09,4.1]))<.002
    assert [r[f'M{i}_C'] for i in range(1,5)]==[-10,0,10,None]
    for taps in [[0,4,0,12,16],[0,4,8,12,14],[0,8,4,12,16],[0,4,8,12,float('nan')]]:
        assert not m.assess(taps,16)['valid']
    print('PASS synthetic ADC, ground drop, absent pack, bad taps, signed temperatures and missing sensor')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('enable assertions')
    board_test()
    sensor_test()
