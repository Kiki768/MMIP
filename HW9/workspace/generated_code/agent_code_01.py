# purpose: 將彩色圖像轉換為棕褐色調
import cv2
import numpy as np

# 讀取圖像
img = cv2.imread('images/old_restored_34e7e62e.png')

# 定義棕褐色調轉換矩陣
sepia_matrix = np.array([[0.393, 0.769, 0.189],
                         [0.349, 0.686, 0.168],
                         [0.272, 0.534, 0.131]], dtype=np.float32)

# 將圖像轉換為浮點數格式
img_float = img.astype(np.float32)

# 進行棕褐色調轉換
sepia_img = cv2.transform(img_float, sepia_matrix)

# 將圖像轉換回uint8格式
sepia_img = np.clip(sepia_img, 0, 255).astype(np.uint8)

# 保存結果
cv2.imwrite('images/old_sepia_34e7e62e.png', sepia_img)