# v0.7: bỏ nút RESET (chạy sau ed6.py)
s=open('sch.py').read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
r("'7. RESET và BOOT0','Giữ BOOT0, bấm rồi nhả RESET: MCU vào\\\\nbộ nạp USB DFU có sẵn trong chip.\\\\nNRST: chip tự kéo lên bên trong.'","'7. BOOT0 và NRST','Nạp DFU: rút hết nguồn, giữ BOOT rồi cắm USB.\\\\nKhông có nút RESET để tránh bấm nhầm khi bay.\\\\nNRST: chip tự kéo lên, C25 lọc nhiễu.'")
r("S('SW1','Switch','SW_Push','RESET',38,88,90,fp=SWF,lcsc='C110153',rp=(-1.9,0),vp=(2.2,0)); gnd((38,90))\n","")
r("wire((38,86),(46,86),(48,86)); junc((46,86)); C('C25','100nF',46,86); label('NRST',(48,86))","wire((40,86),(43,86)); C('C25','100nF',40,86); label('NRST',(43,86))")
r("['rev',Q('0.6')]","['rev',Q('0.7')]")
open('sch.py','w').write(s)
