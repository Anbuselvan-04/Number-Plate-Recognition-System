import os
import paddle
print('paddle_file=', paddle.__file__)
print('version=', paddle.__version__)
print('compiled_with_mkldnn=', paddle.is_compiled_with_mkldnn() if hasattr(paddle,'is_compiled_with_mkldnn') else 'NA')
print('compiled_with_cuda=', paddle.is_compiled_with_cuda() if hasattr(paddle,'is_compiled_with_cuda') else 'NA')
print('compiled_with_npu=', paddle.is_compiled_with_npu() if hasattr(paddle,'is_compiled_with_npu') else 'NA')
print('compiled_with_xpu=', paddle.is_compiled_with_xpu() if hasattr(paddle,'is_compiled_with_xpu') else 'NA')
print('keys', [k for k in dir(paddle) if 'onednn' in k.lower() or 'mkldnn' in k.lower()])
