"""image-collage skill: labeled grid of images."""
import argparse
import math
import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--inputs", nargs="+", required=True)
parser.add_argument("--labels", default="")
parser.add_argument("--output", required=True)
parser.add_argument("--cols", type=int, default=0)
parser.add_argument("--tile-width", type=int, default=400)
args = parser.parse_args()

labels = [s.strip() for s in args.labels.split(",")] if args.labels else []
tiles = []
for i, path in enumerate(args.inputs):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    w = args.tile_width
    img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])))
    caption = np.full((40, w, 3), 255, np.uint8)
    text = labels[i] if i < len(labels) else path.split("/")[-1]
    cv2.putText(caption, text[:40], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    tiles.append(np.vstack([img, caption]))

height = max(t.shape[0] for t in tiles)
tiles = [np.vstack([t, np.full((height - t.shape[0], t.shape[1], 3), 255, np.uint8)]) for t in tiles]
cols = args.cols or len(tiles)
rows = math.ceil(len(tiles) / cols)
tiles += [np.full_like(tiles[0], 255)] * (rows * cols - len(tiles))
grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
cv2.imwrite(args.output, grid)
print(f"collage of {len(args.inputs)} images ({rows}x{cols}) -> {args.output}, size {grid.shape[1]}x{grid.shape[0]}")
