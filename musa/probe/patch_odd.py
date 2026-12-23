"""奇数 group 时退回非 tiled 的逐组 kernel（tiled 路径在奇数 group 下写错位）。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_ODD" in s:
    print("already"); raise SystemExit(0)
old = """  if constexpr (FUSE_SILU_AND_MUL) {
    if (hidden_dim_num_groups <= 4) {"""
assert s.count(old) == 1, s.count(old)
new = """  if constexpr (FUSE_SILU_AND_MUL) {
    // QFNMX_ODD: 奇数个 group 时 tiled 路径（HIDDEN_GROUPS_PER_BLOCK=4）会写错位，
    // 退回非 tiled 的逐组 kernel。
    if (hidden_dim_num_groups % 2 != 0) {
      return false;
    }
    if (hidden_dim_num_groups <= 4) {"""
s = s.replace(old, new, 1)
open(p + ".odd_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("odd-group fallback installed")
