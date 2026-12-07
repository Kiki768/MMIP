---
name: image-collage
description: Combine several images into one labeled side-by-side collage (before/after comparison, result showcase). Use when the user wants to compare or present multiple images together.
---

# Image Collage

Puts 2-12 images into a grid; every tile is resized to the same width and gets a text label underneath.

## Usage

```bash
python scripts/collage.py --inputs <img1> <img2> ... --labels "<label1>,<label2>,..." --output <output path> [--cols N] [--tile-width 400]
```

- Paths are relative to the agent workspace (for example `images/a.png`).
- `--labels`: comma-separated, one per image, **English/ASCII only** (the font has no CJK glyphs).
- `--cols`: images per row (default = number of images, i.e. one row).

## Limitations

Only arranges existing images. It does not edit, filter or restore images.
