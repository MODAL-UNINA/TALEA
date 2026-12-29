"""Splits a composite figure into panels along the white (or black) gutters and saves the crops + a preview with the boxes.
Usage: python3 -I panel_split.py IMG OUTDIR [--min 160] [--thr 0.985] [--boxes x0,y0,x1,y1;...] [--pad 2] [--preview] [--prefix NAME]
Without --boxes: recursive automatic detection (rows/columns, 2 levels). Prints the boxes as JSON. PIL only."""
import sys, os, json
from PIL import Image, ImageDraw, ImageChops
args = sys.argv[1:]; img_path, out = args[0], args[1]
def opt(name, default=None): return args[args.index(name) + 1] if name in args else default
MIN = int(opt("--min", 160)); THR = float(opt("--thr", 0.985)); PAD = int(opt("--pad", 2)); PREVIEW = "--preview" in args
im = Image.open(img_path).convert("RGB"); W, H = im.size
# background mask: white (min channel > 235) or black (max channel < 20)
r, g, b = im.split()
mn = ImageChops.darker(ImageChops.darker(r, g), b); mx = ImageChops.lighter(ImageChops.lighter(r, g), b)
white = mn.point(lambda v: 255 if v > 235 else 0); black = mx.point(lambda v: 255 if v < 20 else 0)
BG = ImageChops.lighter(white, black)  # 255 = background
def profile(box, axis):
    sub = BG.crop(box)
    if axis == "h": return [p / 255 for p in sub.resize((1, sub.height), Image.BOX).getdata()]
    return [p / 255 for p in sub.resize((sub.width, 1), Image.BOX).getdata()]
def runs(mask, minlen):
    res = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]: j += 1
            if j - i >= minlen: res.append((i, j))
            i = j
        else: i += 1
    return res
def split_axis(box, axis):
    x0, y0, x1, y1 = box; bg = [f >= THR for f in profile(box, axis)]; n = len(bg)
    cuts = [0] + [(g0 + g1) // 2 for g0, g1 in runs(bg, 3) if g0 > 0 and g1 < n] + [n]; parts = []
    for c0, c1 in zip(cuts, cuts[1:]):
        s, e = c0, c1
        while s < e and bg[s]: s += 1
        while e > s and bg[e - 1]: e -= 1
        if e - s >= MIN: parts.append((x0, y0 + s, x1, y0 + e) if axis == "h" else (x0 + s, y0, x0 + e, y1))
    return parts
def trim(box):
    x0, y0, x1, y1 = box; rows = [i for i, f in enumerate(profile(box, "h")) if f < THR]; cols = [i for i, f in enumerate(profile(box, "v")) if f < THR]
    return box if not rows or not cols else (x0 + cols[0], y0 + rows[0], x0 + cols[-1] + 1, y0 + rows[-1] + 1)
if opt("--boxes"): boxes = [tuple(int(v) for v in bx.split(",")) for bx in opt("--boxes").split(";")]
else:
    boxes = [trim(c2) for r1 in split_axis((0, 0, W, H), "h") for c1 in split_axis(r1, "v") for r2 in split_axis(c1, "h") for c2 in split_axis(r2, "v")]
    boxes = [bx for bx in boxes if bx[2] - bx[0] >= MIN and bx[3] - bx[1] >= MIN]
os.makedirs(out, exist_ok=True); stem = opt("--prefix") or os.path.splitext(os.path.basename(img_path))[0]
for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
    im.crop((max(0, x0 - PAD), max(0, y0 - PAD), min(W, x1 + PAD), min(H, y1 + PAD))).save(f"{out}/{stem}_p{i:02d}.jpg", quality=95)
if PREVIEW:
    pv = im.copy(); dr = ImageDraw.Draw(pv)
    for i, bx in enumerate(boxes, 1): dr.rectangle(bx, outline="red", width=max(2, W // 400)); dr.text((bx[0] + 6, bx[1] + 6), str(i), fill="red")
    pv.thumbnail((1800, 1800)); pv.save(f"{out}/{stem}_preview.jpg", quality=80)
print(json.dumps({"size": [W, H], "boxes": boxes}))
