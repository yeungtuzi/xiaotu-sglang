"""修 MUSA 量化 kernel：保证 block >= 64 线程，grid 用 ceil_div。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_BLOCK64" in s:
    print("already"); raise SystemExit(0)

g1 = "    grid = dim3(hidden_dim_num_groups / subwarps_per_block, num_tokens_per_expert);"
g2 = ("    grid = dim3(hidden_dim_num_groups / subwarps_per_block, "
      "token_dim_blocks_per_expert, num_local_experts);")
assert s.count(g1) == 1 and s.count(g2) == 1, (s.count(g1), s.count(g2))
FIX = ("    // QFNMX_BLOCK64: 每 block 至少 64 线程（32 线程的 block 在 MUSA 上会出 nan）\n"
       "    while (subwarps_per_block * threads_per_subwarp < 64) {\n"
       "      subwarps_per_block *= 2;\n"
       "    }\n")
s = s.replace(g1, FIX + "    grid = dim3((hidden_dim_num_groups + subwarps_per_block - 1) / subwarps_per_block, num_tokens_per_expert);", 1)
s = s.replace(g2, FIX + "    grid = dim3((hidden_dim_num_groups + subwarps_per_block - 1) / subwarps_per_block, token_dim_blocks_per_expert, num_local_experts);", 1)

# fast kernel 的组越界守卫
old2 = """  const int token_idx = blockIdx.y;
  const int hidden_dim_group_idx = blockIdx.x * subwarps_per_block + subwarp_id;"""
assert s.count(old2) >= 1, s.count(old2)
s = s.replace(old2, old2 + "\n  if (hidden_dim_group_idx >= hidden_dim_num_groups) return;  // QFNMX_BLOCK64", 1)

open(p + ".blk64c_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("block64c installed")
