import torch,time

def status():
    for l in open('/proc/self/status'):
        if l.startswith(('VmLck:','VmPin:','VmRSS:')): print(l.strip())
print('before');status()
x=torch.empty((32,4608,160),dtype=torch.uint8).view(torch.float8_e8m0fnu)
t=time.perf_counter(); y=x.pin_memory()
print('after',y.is_pinned(),round(time.perf_counter()-t,4));status()
print('ulimit read from /proc/self/limits')
for l in open('/proc/self/limits'):
 if 'locked memory' in l.lower():print(l.strip())
