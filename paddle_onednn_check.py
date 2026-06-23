import paddle
print('version', paddle.__version__)
for attr in ['is_compiled_with_onednn', 'is_compiled_with_mkldnn', 'get_flags', 'set_flags','__file__']:
    print(attr, hasattr(paddle, attr))
if hasattr(paddle, 'is_compiled_with_onednn'):
    print('compiled_with_onednn', paddle.is_compiled_with_onednn())
if hasattr(paddle, 'base'):
    print('base.has', [n for n in dir(paddle.base) if 'onednn' in n.lower() or 'mkldnn' in n.lower()][:20])
    print('base.is', hasattr(paddle.base, 'is_compiled_with_onednn'))
    if hasattr(paddle.base, 'is_compiled_with_onednn'):
        print('base.compiled_with_onednn', paddle.base.is_compiled_with_onednn())
