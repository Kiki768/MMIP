# purpose: 對圖像套用徑向暗角效果
import cv2
import numpy as np

# 讀取圖像
img = cv2.imread('images/old_sepia_34e7e62e.png')

# 計算高度和寬度
height, width = img.shape[:2]

# 創建一個高度和寬度相同的坐標網格
x, y = np.meshgrid(np.arange(width), np.arange(height))

# 計算中心點
center_x, center_y = int(width * 0.5), int(height * 0.5)

# 計算距離中心點的距離
distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)

# 計算最大距離
max_distance = np.max(distance)

# 創建一個從0到1的徑向掩模
radial_mask = 1 - distance / max_distance

# 將掩模應用到圖像上
vignette_img = img * radial_mask[:, :, np.newaxis]

# 保存結果
cv2.imwrite('images/old_vintage_34e7e62e.png', vignette_img)