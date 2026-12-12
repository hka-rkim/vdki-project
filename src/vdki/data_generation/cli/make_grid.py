"""Build a labeled comparison grid from one reference image and benchmark results."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TILE_HEIGHT = 600
HEADER_HEIGHT = 40


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="input viewport image")
    parser.add_argument("out", type=Path, help="output grid image")
    parser.add_argument("results", type=Path, nargs="*", help="bench_results.json files")
    args = parser.parse_args()

    tiles = [("Viewport (Input)", Image.open(args.reference).convert("RGB"))]
    for path in args.results:
        for result in json.loads(path.read_text()):
            label = (
                f"{result.get('size', '')} ref {result.get('ref_mp', 1.0)}MP | "
                f"{result['steps']} St. | {result['seconds']:.1f} s"
            )
            image_path = path.parent / Path(result["file"]).name
            tiles.append((label, Image.open(image_path).convert("RGB")))

    tiles = [(label, im.resize((round(im.width * TILE_HEIGHT / im.height), TILE_HEIGHT))) for label, im in tiles]
    cols = min(4, len(tiles))
    rows = -(-len(tiles) // cols)
    width = max(im.width for _, im in tiles)
    row_height = TILE_HEIGHT + HEADER_HEIGHT
    grid = Image.new("RGB", (cols * width, rows * row_height), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=26)
    for i, (label, im) in enumerate(tiles):
        x, y = (i % cols) * width, (i // cols) * row_height
        grid.paste(im, (x, y + HEADER_HEIGHT))
        draw.text((x + 8, y + 6), label, fill="black", font=font)
    grid.save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
