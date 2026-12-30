from pathlib import Path
import csv,gi
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg
import cairo
out=Path(__file__).resolve().parent
r=list(csv.reader((out/'positions.csv').open()))[1:]
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1200" viewBox="0 0 180 135"><rect width="180" height="135" fill="#f4f3ec"/><g font-family="DejaVu Sans" text-anchor="middle">']
def txt(x,y,t,size=2,color='#163c39'):
 s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="bold" fill="{color}">{t}</text>')
def rect(x,y,w,h,c,rd=.25):
 s.append(f'<rect x="{x-w/2}" y="{y-h/2}" width="{w}" height="{h}" fill="{c}" rx="{rd}"/>')
txt(90,6,'MACHIMITO   /   AM32    •    4S    /    77 × 99 mm',3.8)
for side,dx in [('F',8),('B',95)]:
 txt(dx+38.5,12,'MẶT CÔNG SUẤT' if side=='F' else 'MẶT ĐIỀU KHIỂN',2.35)
 s.append(f'<g transform="translate({dx} 15)">')
 rect(38.5,49.5,77,99,'#163b38',1.6)
 rect(38.5,44.5,77,55,'#20544e',0)
 for src,ref,name,x,y,layer,a in r:
  x,y=float(x),float(y)
  if side=='B':x=77-x
  if ref[0]=='H':
   for rad,c in [(2.85,'#92bab0'),(2.5,'#163b38'),(1.6,'#f4f3ec')]:s.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{c}"/>')
   continue
  if layer!=side:continue
  label=''
  w,h,c=1.5,.78,'#a4b6ae'
  if ref[0]=='Q':w,h,c=6.15,5.15,'#121e24' if src=='esc' else '#37444c'
  if ref[0]=='D':w,h,c=(2,1.2,'#192627') if src=='esc' else (7,4.6,'#273134')
  if ref[0]=='U':
   w,h,c=3,3,'#131e25'
   if name.startswith(('DRV','AT32')):w,h,label=5,5,name[:3]
   if name.startswith('ADS'):w,h,label=5,3,'ADC'
   if name.startswith('LMR'):w,h=5,5
  if ref[0]=='L':w,h,c=5.8,5.8,'#77918b'
  if ref=='R1' and src=='power':w,h,c,label=15,7.75,'#b5774d','SHUNT'
  if ref[0]=='J':
   w,h,c,label=7,5.4,'#efc36b',name
   if name.startswith(('5A','5B')):w,h=3.2,4.8
   if name.startswith('M'):w,h=6.3,4.6
   if name.startswith('BULK'):w,h,label=8,4,'CAP'
   if side=='B':
    w,h,c=10,5,'#e1ebe5'
    if name.startswith('SWD'):w,h,c=9,1.5,'#e7bf6c'
    if name=='ESC1':w=14
  if int(float(a))%180:w,h=h,w
  rect(x,y,w,h,c)
  if ref[0]=='Q':
   for u in [-3.02,3.02]:
    for v in [-1.9,-.63,.63,1.9]:rect(x+u,y+v,.56,.64,'#c8cfca',.06)
  if label:txt(x,y+.41,label,1.07 if len(label)>3 or w<4 else 1.3,'#102c30' if ref[0]=='J' else '#f3eee4')
 if side=='F':
  s.append('<rect x="7" y="23" width="63" height="43" fill="none" stroke="#ff976f" stroke-dasharray="1.4 1" stroke-width=".4"/>')
  for y,t in [(40,'24 × FET'),(45,'BSC007'),(50,'63 × 43 mm')]:txt(38.5,y,t,2,'#ffffff')
  for x,t in [(24,'BEC A'),(54,'BEC B')]:txt(x,16.4,t,1.75,'#bfe7d7')
 else:
  txt(38.5,61,'AM32',2.15,'#f6f3eb')
  txt(38.5,65,'4 × SWD',1.65,'#f6f3eb')
 s.append('</g>')
txt(90,121,'Vùng xanh nhạt   /   FC 77 × 55 mm         •         Lỗ M3   /   69 × 47 mm         •         Nét cam   /   Tản nhiệt Pi',2.23)
txt(90,129,'BẢN XẾP THỬ LINH KIỆN    •    CHƯA ĐI DÂY    •    CHƯA XÁC NHẬN 70 A',2.55,'#a34a2e')
s.append('</g></svg>')
svg=''.join(s)
(out/'fit.svg').write_text(svg)
Rsvg.Handle.new_from_data(svg.encode()).get_pixbuf().savev(str(out/'fit.png'),'png',[],[])
