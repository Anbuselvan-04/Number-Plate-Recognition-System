import os
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['FLAGS_enable_mkldnn'] = '0'
os.environ['FLAGS_allocator_strategy'] = 'auto_growth'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
import numpy as np
from paddleocr import PaddleOCR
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
