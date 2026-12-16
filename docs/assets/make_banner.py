import random, cairosvg
W,H=1280,640
BG="#0D1220"; INK="#E8ECF4"; MUTED="#8A94AB"; GRID="#1C2438"
C={"neg":"#F87171","neu":"#F5B942","pos":"#2DD4BF"}
rng=random.Random(11)
truth=[rng.choice(list(C)) for _ in range(9)]
def noisy(acc): return [t if rng.random()<acc else rng.choice([k for k in C if k!=t]) for t in truth]
rows=[("annotator 1",noisy(0.95)),("annotator 2",noisy(0.85)),("annotator 3",noisy(0.5))]
conf=[0.97,0.92,0.99,0.88,0.95,0.81,0.96,0.93,0.9]
s=[]
a=s.append
a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a('<defs><radialGradient id="glow" cx="78%" cy="40%" r="60%"><stop offset="0" stop-color="#1E2B4A"/><stop offset="1" stop-color="'+BG+'"/></radialGradient>'
  '<linearGradient id="flow" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8A94AB" stop-opacity="0.0"/><stop offset="1" stop-color="#2DD4BF" stop-opacity="0.55"/></linearGradient></defs>')
a(f'<rect width="{W}" height="{H}" fill="url(#glow)"/>')
# dot grid
for x in range(20,W,32):
    for y in range(20,H,32):
        a(f'<circle cx="{x}" cy="{y}" r="1" fill="{GRID}"/>')
# --- left: mark + wordmark
mx,my=80,150
# mark: three bars converging into a tag
a(f'<g transform="translate({mx},{my})">'
  f'<rect x="0" y="0" width="34" height="9" rx="4.5" fill="{C["pos"]}"/>'
  f'<rect x="0" y="16" width="26" height="9" rx="4.5" fill="{C["neu"]}"/>'
  f'<rect x="0" y="32" width="34" height="9" rx="4.5" fill="{C["neg"]}" opacity="0.55"/>'
  f'<path d="M44 2 h22 l14 18.5 l-14 18.5 h-22 z" fill="none" stroke="{INK}" stroke-width="4" stroke-linejoin="round"/>'
  f'<circle cx="54" cy="20.5" r="4" fill="{C["pos"]}"/></g>')
a(f'<text x="{mx}" y="{my+125}" font-family="Inter Display" font-weight="800" font-size="78" fill="{INK}" letter-spacing="-2">LabelForge</text>')
a(f'<text x="{mx}" y="{my+175}" font-family="Inter" font-weight="500" font-size="27" fill="{MUTED}">Quality-first data annotation</text>')
a(f'<text x="{mx}" y="{my+210}" font-family="Inter" font-weight="500" font-size="27" fill="{MUTED}">for machine learning</text>')
chips=["Gold checks","Agreement metrics","Dawid–Skene consensus","Active learning","CoNLL · COCO · JSONL"]
x,y=mx,my+270
for c in chips:
    w=len(c)*9.1+30
    if x+w>560: x=mx; y+=46
    a(f'<rect x="{x}" y="{y-24}" width="{w}" height="34" rx="17" fill="#141C2F" stroke="#2A3550"/>')
    a(f'<text x="{x+15}" y="{y-1}" font-family="Inter" font-weight="600" font-size="16" fill="#C9D1E3">{c}</text>')
    x+=w+10
# --- right: annotation matrix -> consensus
ox,oy=625,150; cell=46; gap=9
a(f'<text x="{ox}" y="{oy-22}" font-family="DejaVu Sans Mono" font-size="15" fill="{MUTED}">items →</text>')
for r,(name,labels) in enumerate(rows):
    yy=oy+r*(cell+gap)
    a(f'<text x="{ox+9*(cell+gap)+8}" y="{yy+cell/2+5}" font-family="DejaVu Sans Mono" font-size="14" fill="{MUTED}">{name}</text>')
    for i,l in enumerate(labels):
        xx=ox+i*(cell+gap)
        wrong=l!=truth[i]
        a(f'<rect x="{xx}" y="{yy}" width="{cell}" height="{cell}" rx="10" fill="{C[l]}" opacity="0.85"/>')
        if wrong:
            a(f'<rect x="{xx+1.5}" y="{yy+1.5}" width="{cell-3}" height="{cell-3}" rx="9" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="4 4" opacity="0.7"/>')
# flow: each column's three votes converge to the consensus cell
fy=oy+3*(cell+gap)
for i in range(9):
    xx=ox+i*(cell+gap)+cell/2
    for dx,op in ((-12,0.35),(0,0.6),(12,0.35)):
        a(f'<path d="M{xx+dx} {fy-2} C{xx+dx} {fy+25} {xx} {fy+25} {xx} {fy+52}" fill="none" stroke="{MUTED}" stroke-width="2" stroke-linecap="round" opacity="{op}"/>')
    a(f'<path d="M{xx-6} {fy+48} L{xx} {fy+56} L{xx+6} {fy+48}" fill="none" stroke="{C["pos"]}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')
cy=fy+72
a(f'<text x="{ox+9*(cell+gap)+8}" y="{cy+cell/2+5}" font-family="DejaVu Sans Mono" font-size="14" font-weight="bold" fill="{INK}">consensus</text>')
for i,l in enumerate(truth):
    xx=ox+i*(cell+gap)
    a(f'<rect x="{xx}" y="{cy}" width="{cell}" height="{cell}" rx="10" fill="{C[l]}"/>')
    a(f'<path d="M{xx+16} {cy+27} l7 7 l13 -14" fill="none" stroke="{BG}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
    # confidence bar
    a(f'<rect x="{xx}" y="{cy+cell+10}" width="{cell}" height="5" rx="2.5" fill="#1F2840"/>')
    a(f'<rect x="{xx}" y="{cy+cell+10}" width="{cell*conf[i]:.1f}" height="5" rx="2.5" fill="{INK}" opacity="0.75"/>')
a(f'<text x="{ox}" y="{cy+cell+42}" font-family="DejaVu Sans Mono" font-size="14" fill="{MUTED}">posterior confidence</text>')
# legend
lx,ly=ox,cy+cell+92
for k,name in [("neg","negative"),("neu","neutral"),("pos","positive")]:
    a(f'<rect x="{lx}" y="{ly-13}" width="16" height="16" rx="4" fill="{C[k]}"/>')
    a(f'<text x="{lx+24}" y="{ly+1}" font-family="Inter" font-size="16" fill="{MUTED}">{name}</text>')
    lx+=122
a(f'<rect x="{lx+10}" y="{ly-13}" width="16" height="16" rx="4" fill="none" stroke="{INK}" stroke-width="1.5" stroke-dasharray="3 3"/>')
a(f'<text x="{lx+34}" y="{ly+1}" font-family="Inter" font-size="16" fill="{MUTED}">disagrees with consensus</text>')
a('</svg>')
svg="\n".join(s)
open("docs/assets/labelforge-banner.svg","w").write(svg)
cairosvg.svg2png(bytestring=svg.encode(),write_to="docs/assets/labelforge-banner.png",output_width=W*2,output_height=H*2)
