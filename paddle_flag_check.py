import paddle
print('has set_flags', hasattr(paddle, 'set_flags'))
print('has get_flags', hasattr(paddle, 'get_flags'))
try:
    print('FLAGS_use_mkldnn', paddle.get_flags(['FLAGS_use_mkldnn']))
except Exception as e:
    print('get_flags failed', e)
try:
    paddle.set_flags({'FLAGS_use_mkldnn':0, 'FLAGS_enable_mkldnn':0})
    print('set_flags ok')
    print('FLAGS_use_mkldnn', paddle.get_flags(['FLAGS_use_mkldnn']))
except Exception as e:
    print('set_flags failed', e)
