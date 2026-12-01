import os, sys, time, gc
import numpy as np
sys.path.insert(0, "/h/xtu")
import xiaotu_moe.loader as loader
H, I, E, K, STRIDE = 5120, 2304, 384, 6, 32
def build(threads, spin):
    os.environ["XIAOTU_MOE_THREADS"] = str(threads)
    os.environ["XIAOTU_MOE_SPIN_IDLE_US"] = str(spin)
    mod = loader.load(force="avx512_bf16_vbmi_mr4nr4")
    cfg = mod.MOEConfigV2(); cfg.num_processes=1; cfg.process_id=0
    cfg.has_gate_proj=True; cfg.expert_num=E; cfg.top_k=K
    cfg.hidden_size=H; cfg.intermediate_size=I; cfg.max_batch_size=128
    cfg.max_num_seqs=256; cfg.stride=STRIDE; cfg.group_min_len=10
    cfg.group_max_len=4096+128; cfg.groupN=1; cfg.groupK=32
    cfg.activation_type=0; cfg.swiglu_limit=10.0
    w13=np.full((E,2*I,H//2),0x22,dtype=np.uint8); w2=np.full((E,H,I//2),0x22,dtype=np.uint8)
    s13=np.full((E,2*I,H//STRIDE),127,dtype=np.uint8); s2=np.full((E,H,I//STRIDE),127,dtype=np.uint8)
    return mod.MOE_MXFP4(cfg,w13,w2,s13,s2,0,0), (w13,w2,s13,s2)
def bench(eng, T, iters=200):
    rng=np.random.default_rng(0)
    ids=rng.integers(0,E,size=(T,K)).astype(np.int32); wts=np.full((T,K),1.0/K,dtype=np.float32)
    x=np.random.randn(T,H).astype(np.float16).view(np.uint16); out=np.zeros((T,H),dtype=np.float32)
    a=(T,K,ids.ctypes.data,wts.ctypes.data,x.ctypes.data,out.ctypes.data)
    for _ in range(20): eng.cpu_prefill(*a)
    t0=time.perf_counter()
    for _ in range(iters): eng.cpu_prefill(*a)
    return (time.perf_counter()-t0)/iters*1e6
for threads in (64, 128):
    for spin in (0, 5000, 50000):
        eng, keep = build(threads, spin)
        r1, r4, r16 = bench(eng,1), bench(eng,4), bench(eng,16)
        print(f"threads={threads:3d} spin={spin:5d}us  T=1 {r1:6.1f}  T=4 {r4:6.1f}  T=16 {r16:7.1f} us"
              f"   per-pair T16 {r16/96:5.1f} us", flush=True)
        del eng, keep; gc.collect()
