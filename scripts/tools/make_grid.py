"""Labeled comparison grid from bench_results.json files: make_grid.py REFERENCE OUT.png RESULTS.json [...]"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ref, out = Path(sys.argv[1]), Path(sys.argv[2])
results = [
    dict(r, file=Path(f).parent / Path(r["file"]).name) for f in sys.argv[3:] for r in json.loads(Path(f).read_text())
]
H = 600
font = ImageFont.load_default(size=26)
tiles = [("Viewport (Input)", Image.open(ref).convert("RGB"))]
tiles += [
    (
        f"{r.get('size', '')} ref {r.get('ref_mp', 1.0)}MP | {r['steps']} St. | {r['seconds']:.1f} s",
        Image.open(r["file"]).convert("RGB"),
    )
    for r in results
]
tiles = [(t, im.resize((round(im.width * H / im.height), H))) for t, im in tiles]
cols = min(4, len(tiles))
rows = -(-len(tiles) // cols)
W = max(im.width for _, im in tiles)
grid = Image.new("RGB", (cols * W, rows * (H + 40)), "white")
d = ImageDraw.Draw(grid)
for i, (t, im) in enumerate(tiles):
    x, y = (i % cols) * W, (i // cols) * (H + 40)
    grid.paste(im, (x, y + 40))
    d.text((x + 8, y + 6), t, fill="black", font=font)
grid.save(out)
print(out)
