"""Generate an aluminium spreader outline and fit-check drawing. Dimensions in mm."""
from pathlib import Path
from math import hypot
base=Path('mechanical')
# Coordinates are relative to top left of ESC, top/component view.
outline=[(.6,2.6),(2.6,.6),(6.0,.6),(7.6,2.2),(7.6,6.6),
         (12,7.5),(65,7.5),(69.4,6.6),(69.4,2.2),(71,.6),
         (74.4,.6),(76.4,2.6),(76.4,6.8),(74.6,8.1),(68.5,8.1),
         (68.5,46.9),(74.6,46.9),(76.4,48.2),(76.4,52.4),
         (74.4,54.4),(71,54.4),(69.4,52.8),(69.4,48.4),
         (65,47.5),(12,47.5),(7.6,48.4),(7.6,52.8),(6,54.4),
         (2.6,54.4),(.6,52.4),(.6,48.2),(2.4,46.9),(8.5,46.9),
         (8.5,8.1),(2.4,8.1),(.6,6.8)]
holes=[(4,4),(73,4),(4,51),(73,51)]
# DXF uses a bottom-left origin. The four M3 posts clamp the spreader.
lines=['0','SECTION','2','HEADER','9','$INSUNITS','70','4','0','ENDSEC','0','SECTION','2','ENTITIES']
for (x,y),(u,w) in zip(outline,outline[1:]+outline[:1]):
    lines+=['0','LINE','8','CUT','10',x,'20',round(55-y,3),'11',u,'21',round(55-w,3)]
for x,y in holes:
    lines+=['0','CIRCLE','8','CUT','10',x,'20',55-y,'40',1.7]
lines+=['0','ENDSEC','0','EOF']
(base/'spreader.dxf').write_text('\n'.join(map(str,lines))+'\n')
(base/'spreader.scad').write_text('''// Millimetres, bottom-left origin. Trial dimensions only.
thickness=2;
$fn=64;
difference() {
    linear_extrude(thickness) polygon(points=%s);
    for(p=%s) translate([p.x,p.y,-1]) cylinder(h=thickness+2, d=3.4);
}
'''%([[x,round(55-y,2)] for x,y in outline],holes))
svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="148mm" height="105mm" viewBox="0 0 148 105">
<rect width="148" height="105" fill="#f5f5ee"/>
<g font-family="DejaVu Sans, sans-serif" fill="#163b35">
<text x="8" y="10" font-size="4.4" font-weight="bold">Machimito   /   4S</text>
<text x="140" y="10" font-size="2.8" text-anchor="end">01    •    TOP    /    mm    /    1:1</text>
<path d="M8 14 H140" stroke="#739890" stroke-width=".3"/>
<g transform="translate(10,26)">
<rect width="77" height="55" fill="#264c42" rx="3"/>''']
def rect(x,y,w,h,fill):
    svg.append(f'<rect x="{x-w/2}" y="{y-h/2}" width="{w}" height="{h}" rx=".25" fill="{fill}"/>')
for x in (13,23,54,64):
    for y in (3.4,51.6):rect(x,y,7,5.4,'#e6b764')
for i in range(6):
    for x in (4,73):rect(x,11.5+6.4*i,6.3,4.6,'#e6b764')
    for x in (15,24.5,52.5,62):rect(x,11.5+6.4*i,6.15,5.15,'#112526')
svg.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in outline)+'" fill="#92d8cd" fill-opacity=".5" stroke="#29dfc3" stroke-width=".35"/>')
for x,y in holes:
    svg.append(f'<circle cx="{x}" cy="{y}" r="1.7" fill="#f5f5ee"/>')
svg.append('''<rect x="7" y="6" width="63" height="43" stroke="#ff9868" stroke-dasharray="1 .7" fill="none" stroke-width=".35"/>
<path d="M4 -1 V-5 H73 V-1 M78 4 H82 V51 H78" stroke="#163b35" stroke-width=".22" fill="none"/>
<text font-size="2.6" x="38.5" y="-6.3" text-anchor="middle">69</text>
<text font-size="2.6" x="83.2" y="28">47</text>
<text font-size="2.8" x="38.5" y="26.4" text-anchor="middle" fill="white">24 × TDSON</text>
<text font-size="2.4" x="38.5" y="30.2" text-anchor="middle" fill="white">60 × 40</text>
</g>
<g transform="translate(101,27)" font-size="2.5">
<text y="0" font-weight="bold">4 × Ø3.4  /  M3</text>
<text y="4">PCB holes Ø3.2</text>
<rect y="10" width="7" height="1" fill="#46b8a5"/>
<text y="15">2 mm Al spreader</text>
<text y="19">Insulate both sides</text>
<rect y="25" width="7" height="1" fill="#ff9868"/>
<text y="30">63 × 43 cooler envelope</text>
<text y="34">Verify wire clearance</text>
<rect y="40" width="7" height="1" fill="#e6b764"/>
<text y="45">Keep solder joints clear</text>
<text y="49">of all metal parts</text>
</g>
<path d="M10 92 v-2 h20 v2" stroke="#163b35" fill="none" stroke-width=".35"/>
<text x="10" y="96" font-size="2.5">20 mm scale check</text>
<text x="140" y="95" text-anchor="end" font-size="2.5">FIT CHECK ONLY    /    Print at 100%</text>
</g></svg>''')
(base/'fit.svg').write_text('\n'.join(svg))
