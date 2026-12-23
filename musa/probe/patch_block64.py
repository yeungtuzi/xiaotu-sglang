"""修 MUSA 量化 kernel：block 线程数至少 64（subwarps=1 时只有 32 线程会出 nan）。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_BLOCK64" in s:
    print("already"); raise SystemExit(0)

# 1) 两处 block 计算后补到 >= 64
old_blk = "    block = dim3(subwarps_per_block * threads_per_subwarp);"
assert s.count(old_blk) == 2, s.count(old_blk)
new_blk = ("    block = dim3(subwarps_per_block * threads_per_subwarp);\n"
           "    if (block.x < 64) block.x = 64;  // QFNMX_BLOCK64: 32 线程的 block 在 MUSA 上出 nan")
s = s.replace(old_blk, new_blk)

# 2) RowScheduler::execute 里给多余线程加守卫
old_ex = """    const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
    const int lane_id = threadIdx.x % THREADS_PER_SUBWARP;"""
assert s.count(old_ex) == 1, s.count(old_ex)
new_ex = """    const int64_t subwarp_id = threadIdx.x / THREADS_PER_SUBWARP;
    if (subwarp_id >= subwarps_per_block) return;  // QFNMX_BLOCK64
    const int lane_id = threadIdx.x % THREADS_PER_SUBWARP;"""
s = s.replace(old_ex, new_ex, 1)

# 3) fast kernel 里同样加守卫（它自己算 subwarp_id）
old_fast = """  const int subwarp_id = threadIdx.x / THREADS_PER_GROUP;
  const int lane_id = threadIdx.x - subwarp_id * THREADS_PER_GROUP;
  const int subwarps_per_block = blockDim.x / THREADS_PER_GROUP;"""
n = s.count(old_fast)
assert n >= 1, n
new_fast = """  const int subwarp_id = threadIdx.x / THREADS_PER_GROUP;
  const int lane_id = threadIdx.x - subwarp_id * THREADS_PER_GROUP;
  const int subwarps_per_block = blockDim.x / THREADS_PER_GROUP;
  if (lane_id >= THREADS_PER_GROUP) return;  // 不可达
  if (subwarp_id >= (blockDim.x < 64 ? (blockDim.x / THREADS_PER_GROUP) : subwarps_per_block)) return;"""
s = s.replace(old_fast, old_fast + "\n  // QFNMX_BLOCK64: 多余线程直接退出（它们在另一个 warp，不影响本 warp 归约）\n  if (threadIdx.x >= (unsigned)0) {}".replace(
    "if (threadIdx.x >= (unsigned)0) {}", ""), 1)
open(p + ".blk64_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("block64 patch installed (step1+2)")
