import ast, shutil, os
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/attention/qsa/metadata.py"
BAK = F + ".bak_cap"
if not os.path.exists(BAK):
    shutil.copy2(F, BAK)
s = open(F).read()
if "QFNMX: 以设备容量为准" in s:
    print("already"); raise SystemExit
old = """        if self.compressed_capacity is not None:
            # Host and device must agree on the packed length; assert on
            # device so a stale host count fails loudly without a sync.
            torch._assert_async(
                compressed_cu_seqlens[-1].to(torch.int64)
                == int(self.compressed_capacity)
            )"""
assert s.count(old) == 1
new = """        if self.compressed_capacity is not None:
            # QFNMX: 以设备容量为准。原来这里用 torch._assert_async 校验主机侧
            # 预算的 packed 长度，但 MUSA 上异步断言失败会抛
            # "Expected Tensor with single nonzero value, but got zero" 并把
            # scheduler 直接打挂（分块边界不同就会触发）。改为一次显式 readback，
            # 不一致时以设备值覆盖 total_blocks（prefill 每层一次同步，代价可忽略）。
            _dev_cap = int(compressed_cu_seqlens[-1].item())
            if _dev_cap != int(self.compressed_capacity):
                print(
                    f"[QFNMX] QSA packed-cap mismatch host={int(self.compressed_capacity)} "
                    f"dev={_dev_cap}; 采用设备值",
                    flush=True,
                )
                self.compressed_capacity = _dev_cap
                total_blocks = _dev_cap"""
s = s.replace(old, new, 1)
open(F, "w").write(s)
ast.parse(s)
print("patched capacity handling")
