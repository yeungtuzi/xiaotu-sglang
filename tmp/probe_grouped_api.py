import torch, inspect
print('grouped_mm', hasattr(torch, '_grouped_mm'), flush=True)
print('scaled_grouped_mm', hasattr(torch, '_scaled_grouped_mm'), flush=True)
for name in ('_grouped_mm', '_scaled_grouped_mm'):
    fn = getattr(torch, name, None)
    if fn is not None:
        try:
            print(name, inspect.signature(fn), flush=True)
        except Exception as e:
            print(name, 'sig unavailable', e, flush=True)
        doc = (fn.__doc__ or '')[:800]
        print('---doc---', doc, flush=True)
