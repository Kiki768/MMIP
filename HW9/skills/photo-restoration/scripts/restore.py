"""photo-restoration skill: denoise -> gray-world white balance -> CLAHE -> unsharp mask."""
import argparse
import cv2
import numpy as np


def metrics(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    noise = float(np.median(np.abs(gray - cv2.medianBlur(gray.astype(np.uint8), 3))))
    means = img.reshape(-1, 3).mean(0)
    return {"noise": round(noise, 2), "contrast": round(float(gray.std()), 1),
            "color_cast": round(float(means.max() - means.min()), 1)}


parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--strength", default="medium", choices=["light", "medium", "strong"])
args = parser.parse_args()

img = cv2.imread(args.input)
if img is None:
    raise SystemExit(f"cannot read {args.input}")
h = {"light": 5, "medium": 10, "strong": 16}[args.strength]

out = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)                 # 1. denoise
means = out.reshape(-1, 3).mean(0)                                             # 2. gray-world white balance
out = np.clip(out * (means.mean() / means), 0, 255).astype(np.uint8)
lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)                                     # 3. CLAHE
lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
out = cv2.addWeighted(out, 1.5, cv2.GaussianBlur(out, (0, 0), 2), -0.5, 0)      # 4. unsharp mask

cv2.imwrite(args.output, out)
print(f"restored ({args.strength}) -> {args.output}")
print("before:", metrics(img))
print("after: ", metrics(out))
