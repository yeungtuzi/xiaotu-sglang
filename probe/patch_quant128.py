"""修 MUSA 量化 kernel：让每组覆盖 128 个元素（16 线程 x 4 x 2 趟）。
原实现只覆盖前 64 个，后一半 output_q 保持未初始化。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_QUANT128" in s:
    print("already"); raise SystemExit(0)

old = """  uint64_t input_primary_u64 = *reinterpret_cast<const uint64_t*>(input + input_group_start_offset + elem_offset);
  half* input_primary_vec = reinterpret_cast<half*>(&input_primary_u64);
  uint64_t input_secondary_u64 =
      *reinterpret_cast<const uint64_t*>(input + input_group_start_offset + hidden_size + elem_offset);
  half* input_secondary_vec = reinterpret_cast<half*>(&input_secondary_u64);

  float values[FP8_FAST_VEC_ELEMS];
  float local_absmax = LOCAL_ABSMAX_ABS;

#pragma unroll
  for (uint32_t j = 0; j < FP8_FAST_VEC_ELEMS; ++j) {
    half val_lowprec = static_cast<half>(fast_silu_musa(static_cast<float>(input_primary_vec[j]))) *
                       input_secondary_vec[j];
    const float val = static_cast<float>(val_lowprec);
    values[j] = val;
    local_absmax = fmaxf(local_absmax, fabsf(val));
  }
"""
new = """  // QFNMX_QUANT128: 一个 group 有 GROUP_SIZE 个元素，但 16 线程 x 4 = 只有 64 个，
  // 原实现只处理前半段，导致 output_q 后一半永远是未初始化内存。这里按趟循环覆盖全组。
  constexpr int QFNMX_PASSES = GROUP_SIZE / (THREADS_PER_GROUP * FP8_FAST_VEC_ELEMS);
  static_assert(QFNMX_PASSES >= 1, "group_size must cover at least one pass");
  float values[QFNMX_PASSES][FP8_FAST_VEC_ELEMS];
  float local_absmax = LOCAL_ABSMAX_ABS;

#pragma unroll
  for (int qp = 0; qp < QFNMX_PASSES; ++qp) {
    const int pass_off = elem_offset + qp * (THREADS_PER_GROUP * FP8_FAST_VEC_ELEMS);
    uint64_t input_primary_u64 =
        *reinterpret_cast<const uint64_t*>(input + input_group_start_offset + pass_off);
    half* input_primary_vec = reinterpret_cast<half*>(&input_primary_u64);
    uint64_t input_secondary_u64 =
        *reinterpret_cast<const uint64_t*>(input + input_group_start_offset + hidden_size + pass_off);
    half* input_secondary_vec = reinterpret_cast<half*>(&input_secondary_u64);
#pragma unroll
    for (uint32_t j = 0; j < FP8_FAST_VEC_ELEMS; ++j) {
      half val_lowprec = static_cast<half>(fast_silu_musa(static_cast<float>(input_primary_vec[j]))) *
                         input_secondary_vec[j];
      const float val = static_cast<float>(val_lowprec);
      values[qp][j] = val;
      local_absmax = fmaxf(local_absmax, fabsf(val));
    }
  }
"""
assert s.count(old) == 1, ("anchor", s.count(old))
s = s.replace(old, new, 1)

old2 = """  const int64_t output_offset =
      (static_cast<int64_t>(token_idx) * hidden_dim_num_groups + hidden_dim_group_idx) * GROUP_SIZE + elem_offset;
  const uint32_t output_buf = pack_quant4<int8_t>(values, y_scale);
  *reinterpret_cast<uint32_t*>(output_q + output_offset) = output_buf;"""
new2 = """#pragma unroll
  for (int qp = 0; qp < QFNMX_PASSES; ++qp) {  // QFNMX_QUANT128
    const int64_t output_offset =
        (static_cast<int64_t>(token_idx) * hidden_dim_num_groups + hidden_dim_group_idx) * GROUP_SIZE +
        elem_offset + qp * (THREADS_PER_GROUP * FP8_FAST_VEC_ELEMS);
    const uint32_t output_buf = pack_quant4<int8_t>(values[qp], y_scale);
    *reinterpret_cast<uint32_t*>(output_q + output_offset) = output_buf;
  }"""
assert s.count(old2) == 1, ("anchor2", s.count(old2))
s = s.replace(old2, new2, 1)
open(p + ".q128_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("quant128 patch installed")
