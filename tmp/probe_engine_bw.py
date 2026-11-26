"""J244：引擎 decode 带宽探针（仅调参用）。

构造 NENG 个引擎（默认 8），每次调用用**随机路由**（冷权重），测每次调用耗时与等效带宽：
    每层读取 = 6 专家 × 18 MB ≈ 108 MB
用于扫 XIAOTU_MOE_THREADS / XIAOTU_MOE_SHARD_HUGEPAGE 等参数。
"""
import os, sys, time, numpy as np
sys.path.insert(0, "/h/xtu")
import torch  # noqa: F401  (engine 需要 torch 已加载)
import xiaotu_moe as xm

E, H, I, K, GK = 384, 5120, 2304, 6, 32
NENG = int(os.environ.get("NENG", "8"))
REP = int(os.environ.get("REP", "50"))
print(f"variant={xm.__variant__} threads={os.environ.get('XIAOTU_MOE_THREADS','<default>')} "
      f"hugepage={os.environ.get('XIAOTU_MOE_SHARD_HUGEPAGE','<unset>')} neng={NENG}", flush=True)

rng = np.random.default_rng(7)
w13 = np.zeros((E, 2 * I, H // 2), dtype=np.uint8)
w2 = np.zeros((E, H, I // 2), dtype=np.uint8)
s13 = np.zeros((E, 2 * I, H // GK), dtype=np.uint8)
s2 = np.zeros((E, H, I // GK), dtype=np.uint8)

cfg = xm.MOEConfigV2()
cfg.num_processes = 1; cfg.process_id = 0; cfg.gpu_id = 0
cfg.has_gate_proj = True; cfg.expert_num = E; cfg.top_k = K
cfg.hidden_size = H; cfg.intermediate_size = I
cfg.max_batch_size = int(os.environ.get("MAXBS", "32")); cfg.max_num_seqs = 256
cfg.stride = 32; cfg.group_min_len = 10; cfg.group_max_len = 4096 + 128
cfg.groupN = 1; cfg.groupK = 32; cfg.activation_type = 0
engs = [xm.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0) for _ in range(NENG)]
print(f"built {len(engs)} engines", flush=True)

x = np.zeros((1, H), dtype=np.uint16)
out = np.zeros((1, H), dtype=np.float32)
ids = rng.integers(0, E, size=(1, K)).astype(np.int32)
wts = rng.uniform(-1, 1, size=(1, K)).astype(np.float32)

for e in engs:
    e.cpu_prefill(1, K, ids, wts, x, out)
t0 = time.perf_counter()
n = 0
for r in range(REP):
    for e in engs:
        ids = rng.integers(0, E, size=(1, K)).astype(np.int32)
        e.cpu_prefill(1, K, ids, wts, x, out)
        n += 1
dt = (time.perf_counter() - t0) / n * 1000
by = 6 * 18 * 1024 * 1024
print(f"per-call {dt:.3f} ms  -> {by/dt/1e9:.1f} GB/s  (假设每层读 108 MB)", flush=True)
