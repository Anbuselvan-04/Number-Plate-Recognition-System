import numpy as np
from paddleocr import PaddleOCR
print('init')
reader = PaddleOCR(use_angle_cls=False, lang='en')
print('initialized')
img = np.ones((128,256,3), dtype=np.uint8) * 255
try:
    print('running ocr det=False')
    result = reader.ocr(img, det=False, rec=True, cls=False)
    print('result', result)
except Exception as e:
    import traceback
    traceback.print_exc()
