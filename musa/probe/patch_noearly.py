"""tiled kernel：去掉归约前的早退，改成钳制索引 + 守卫写回。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_NOEARLY" in s:
    print("already"); raise SystemExit(0)
old = """  const int token_idx = blockIdx.y * TOKEN_GROUPS_PER_BLOCK + token_tile_idx;
  const int hidden_dim_group_idx = blockIdx.x * HIDDEN_GROUPS_PER_BLOCK + hidden_tile_idx;
  if (token_idx >= num_tokens_per_expert || hidden_dim_group_idx >= hidden_dim_num_groups) {
    return;
  }"""
assert s.count(old) == 1, s.count(old)
new = """  int token_idx = blockIdx.y * TOKEN_GROUPS_PER_BLOCK + token_tile_idx;
  int hidden_dim_group_idx = blockIdx.x * HIDDEN_GROUPS_PER_BLOCK + hidden_tile_idx;
  // QFNMX_NOEARLY: 不能在 GroupReduceMax（满掩码 __shfl_xor_sync）之前 return，
  // 否则 warp 内部分 lane 缺席 => 未定义行为（实测奇数 group 时出 nan）。
  // 改为钳制索引让所有 lane 都参与归约，只在写回时守卫。
  const bool qfnmx_active = (token_idx < num_tokens_per_expert) &&
                            (hidden_dim_group_idx < hidden_dim_num_groups);
  if (token_idx >= num_tokens_per_expert) token_idx = num_tokens_per_expert - 1;
  if (hidden_dim_group_idx >= hidden_dim_num_groups) hidden_dim_group_idx = hidden_dim_num_groups - 1;"""
s = s.replace(old, new, 1)

# 写回加守卫：scale 与 q 两处
old_s = """  if (lane_id == 0) {
    output_s[static_cast<int64_t>(token_idx) * hidden_dim_num_groups + hidden_dim_group_idx] = y_scale_inv;
  }"""
if s.count(old_s) == 1:
    s = s.replace(old_s, """  if (lane_id == 0 && qfnmx_active) {  // QFNMX_NOEARLY
    output_s[static_cast<int64_t>(token_idx) * hidden_dim_num_groups + hidden_dim_group_idx] = y_scale_inv;
  }""", 1)
    print("scale guard added")
old_q = """  const uint32_t output_buf = pack_quant4<int8_t>(values, y_scale);
  *reinterpret_cast<uint32_t*>(output_q + output_offset) = output_buf;"""
if s.count(old_q) == 1:
    s = s.replace(old_q, """  if (qfnmx_active) {  // QFNMX_NOEARLY
    const uint32_t output_buf = pack_quant4<int8_t>(values, y_scale);
    *reinterpret_cast<uint32_t*>(output_q + output_offset) = output_buf;
  }""", 1)
    print("q guard added")
open(p + ".noearly_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("noearly patch installed")
