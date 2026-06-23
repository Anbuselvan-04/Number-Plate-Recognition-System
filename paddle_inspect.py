import paddle
print('paddle_file=', paddle.__file__)
print('version=', paddle.__version__)
for name in ['is_compiled_with_mkldnn','is_compiled_with_cuda','is_compiled_with_npu','is_compiled_with_xpu']:
    print(name, hasattr(paddle, name) and getattr(paddle, name)())
print('dir_match=', [k for k in dir(paddle) if 'onednn' in k.lower() or 'mkldnn' in k.lower()])
