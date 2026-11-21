"""修 MUSA 量化 kernel：block 至少 64 线程（subwarps=1 时只有 32 线程会出 nan）。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_BLOCK64" in s:
    print("already"); raise SystemExit(0)

# 1) RowScheduler::compute_exec_config：保证 block >= 64，grid 用 ceil_div
old = """    grid = dim3(hidden_dim_num_groups / subwarps_per_block, num_tokens_per_expert);
    block = dim3(subwarps_per_block * threads_per_subwarp);"""
assert s.count(old) == 2, s.count(old)
new = """    // QFNMX_BLOCK64: 每 block 至少 64 线程（32 线程在 MUSA 上会出 nan）
    while (subwarps_per_block * threads_per_subwarp < 64) {
      subwarps_per_block *= 2;
    }
    grid = dim3((hidden_dim_num_groups + subwarps_per_block - 1) / subwarps_per_block,
                num_tokens_per_expert);
    block = dim3(subwarps_per_block * threads_per_subwarp);"""
s = s.replace(old, new)

# 2) fast kernel：组越界守卫（同一 warp 内 group 相同，整 warp 一起返回，安全）
old2 = """  const int token_idx = blockIdx.y;
  const int hidden_dim_group_idx = blockIdx.x * subwarps_per_block + subwarp_id;
  const int hidden_size = hidden_dim_num_groups * GROUP_SIZE;"""
n2 = s.count(old2)
assert n2 >= 1, n2
new2 = """  const int token_idx = blockIdx.y;
  const int hidden_dim_group_idx = blockIdx.x * subwarps_per_block + subwarp_id;
  if (hidden_dim_group_idx >= hidden_dim_num_groups) return;  // QFNMX_BLOCK64
  const int hidden_size = hidden_dim_num_groups * GROUP_SIZE;"""
s = s.replace(old2, new2, 1)
open(p + ".blk64b_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("block64 patch installed")
