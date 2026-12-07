---
name: photo-restoration
description: Restore old or low-quality photos - removes noise, fixes color cast (white balance), boosts faded contrast and sharpens blur. Use when a photo looks noisy, faded, yellowish or blurry.
---

# Photo Restoration

Repairs a damaged photo with a fixed, well-tested pipeline:

1. **Denoise**: non-local means (`cv2.fastNlMeansDenoisingColored`)
2. **White balance**: gray-world assumption, removes yellow / blue color cast
3. **Contrast**: CLAHE on the L channel of LAB (fixes faded photos)
4. **Sharpen**: unsharp mask

## Usage

```bash
python scripts/restore.py --input <image path> --output <output path> [--strength light|medium|strong]
```

- Paths are relative to the agent workspace (for example `images/old_photo.jpg`).
- `--strength`: `light` for slightly damaged photos, `medium` (default), `strong` for very noisy photos.
- The script prints before/after metrics: noise level, contrast, color cast.

## Limitations

This skill only **repairs** photos. It does NOT do artistic effects
(sepia, vintage, vignette, cartoon, sketch, filters), cropping, or resizing.
