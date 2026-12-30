#!/usr/bin/env python3
"""Check linker ranges and reset vectors in the two bench images. Does not flash."""
from pathlib import Path
import sys

def read_image(path, start, stop, ram_end):
    base=0
    data={}
    eof=False
    for line in path.read_text().splitlines():
        if eof or not line.startswith(':'):
            raise ValueError('bad record order')
        raw=bytes.fromhex(line[1:])
        if len(raw)!=raw[0]+5 or sum(raw)%256:
            raise ValueError('bad length or checksum')
        offset=int.from_bytes(raw[1:3],'big')
        kind=raw[3]
        payload=raw[4:-1]
        if kind==4:
            base=int.from_bytes(payload,'big')<<16
        elif kind==0:
            for i,value in enumerate(payload,base+offset):
                if i in data or not start<=i<stop:
                    raise ValueError(f'overlap or address outside allocated region {i:#010x}')
                data[i]=value
        elif kind==1:
            eof=True
        elif kind!=5:
            raise ValueError('unexpected record')
    def word(address):
        return int.from_bytes(bytes(data[x] for x in range(address,address+4)),'little')
    sp=word(start)
    reset=word(start+4)
    if not eof or not 0x20000000<sp<=ram_end or sp%8 or not reset&1 or reset-1 not in data:
        raise ValueError('invalid file end or reset vector')
    print(f'{path.name}  {len(data)} bytes  SP {sp:#010x}  reset {reset:#010x}')
    return data

if __name__=='__main__':
    folder=Path(sys.argv[1])
    bl=read_image(folder/'AM32_F421_BOOTLOADER_PA2_V20.hex',0x08000000,0x08001000,0x20001000)
    app=read_image(folder/'AM32_MACHIMITO_F421_2.22.hex',0x08001000,0x08007c00,0x20003c00)
    if bytes(app[i] for i in range(0x08007be0,0x08007bee))!=b'MACHIMITO_F421':
        raise ValueError('wrong app identifier')
    if len([i for i in bl if i>=0x08000fe0])!=28:
        raise ValueError('unexpected bootloader device info')
    print('PASS image regions, record checksums, vectors, device info length and target name')
