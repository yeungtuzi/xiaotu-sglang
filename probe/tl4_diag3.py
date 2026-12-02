import sys, torch
sys.path.insert(0, "/h/sglang-qsa/python"); sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0); torch.musa.set_device(0)
K, N = 128, 64
def probe(byte_pos, nib_hi, x_pos, scale_kblock=None):
    packed = torch.zeros((1, N, K // 2), dtype=torch.uint8)
    packed[0, :, byte_pos] = 0x20 if nib_hi else 0x02      # 0x02: lo=m2(1.0); 0x20: hi=m2(1.0)
    scales = torch.full((1, N // 32, K // 32), 127, dtype=torch.uint8)
    if scale_kblock is not None:
        scales[0, :, scale_kblock] = 128                    # 2x
    x = torch.zeros(1, K, dtype=torch.bfloat16); x[0, x_pos] = 1.0
    out = tl4.mxfp4_gemv_batched(x.to(dev), packed.to(dev), scales.to(dev))[0, 0, 0].item()
    want = (2.0 if scale_kblock is not None else 1.0)
    print(f"byte={byte_pos:3d} hi={int(nib_hi)} x_pos={x_pos:3d} scale_k={scale_kblock} -> got {out:.3f} want {want:.3f} {'OK' if abs(out-want)<1e-3 else 'BAD'}", flush=True)
probe(2, False, 4)
probe(17, False, 34, scale_kblock=1)      # byte17 -> k34 -> block 1
probe(17, False, 34, scale_kblock=0)      # wrong block -> should stay 1.0
probe(33, False, 66, scale_kblock=2)      # byte33 -> k66 -> block 2
probe(47, True, 95, scale_kblock=2)       # byte47 hi -> k95 -> block 2
