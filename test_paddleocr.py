from paddleocr import PaddleOCR
import numpy as np
import cv2
print('init')
reader = PaddleOCR(use_angle_cls=False, lang='en')
print('initialized')
img = np.ones((128,256,3), dtype=np.uint8) * 255
try:
    print('running ocr')
    result = reader.ocr(img, cls=False)
    print('result', result)
except Exception as e:
    import traceback
    traceback.print_exc()
