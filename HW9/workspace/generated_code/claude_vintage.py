# purpose: 對修復後的照片套用棕褐色調（sepia）與徑向暗角（vignette）
# 由 Claude Code 自行撰寫：photo-restoration 明列不做藝術效果，image-collage 只負責排版
import cv2
import numpy as np

img = cv2.imread("images/claude_restored.png")
if img is None:
    raise SystemExit("cannot read images/claude_restored.png")
h, w = img.shape[:2]

# 1. sepia：在 RGB 空間做 3x3 色彩矩陣轉換
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
sepia_matrix = np.array([[0.393, 0.769, 0.189],
                         [0.349, 0.686, 0.168],
                         [0.272, 0.534, 0.131]], dtype=np.float32)
sepia = rgb @ sepia_matrix.T

# 2. vignette：中心為 1、四角約 0.45 的徑向亮度遮罩
y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
r = np.sqrt(x ** 2 + y ** 2) / np.sqrt(2)          # 0（中心）~ 1（角落）
mask = 1 - 0.55 * r ** 2
vintage = np.clip(sepia * mask[..., None], 0, 255).astype(np.uint8)

out = cv2.cvtColor(vintage, cv2.COLOR_RGB2BGR)
assert cv2.imwrite("images/claude_vintage.png", out)
print(f"images/claude_vintage.png: {w}x{h}, mask center {mask[h // 2, w // 2]:.2f}, corner {mask[0, 0]:.2f}")
