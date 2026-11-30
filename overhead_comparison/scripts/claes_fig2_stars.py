"""List star markers and axis tick labels of cultivation_numerics.pdf (Claes 2509.05232 v2 source, Fig. 2)."""
import sys, pymupdf
if len(sys.argv) < 2:
    sys.exit("usage: python -I claes_fig2_stars.py <cultivation_numerics.pdf>")
pg = pymupdf.open(sys.argv[1])[0]
print(pg.rect)
for i,p in enumerate(pg.get_drawings()):
    n=len(p["items"]); r=p["rect"]
    if 9 <= n <= 11 and r.width < 8 and r.height < 8:
        f=p.get("fill"); f=tuple(round(c,3) for c in f) if f else None
        print("star?", i, n, f, round((r.x0+r.x1)/2,2), round((r.y0+r.y1)/2,2))
for b in pg.get_text("dict")["blocks"]:
    for l in b.get("lines",[]):
        t="".join(s["text"] for s in l["spans"]); bb=l["bbox"]
        print("txt", repr(t), [round(v,1) for v in bb])
