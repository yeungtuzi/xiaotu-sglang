"""把 MUSA 图捕获的 capture_error_mode 默认从 global 改成 relaxed。

依据（本机实验，见 dev-docs §30）：
  global 模式：捕获区内 torch.empty 分配 -> RuntimeError: operation not permitted when stream is capturing
  relaxed 模式：同一段代码 捕获 + 重放 均正常
MUSA 文档同样提供 musaStreamCaptureModeRelaxed（"宽松模式，允许部分额外操作"）。
"""


def install():
    import torch  # noqa: F401  (torchada 会在此后把 cuda->musa 映射好)

    try:
        cls = torch.musa.MUSAGraph
    except AttributeError:
        return False
    orig = cls.capture_begin
    if getattr(orig, "_relaxed_patched", False):
        return True

    def capture_begin(self, pool=None, capture_error_mode="relaxed"):
        if capture_error_mode == "global":
            capture_error_mode = "relaxed"
        return orig(self, pool=pool, capture_error_mode=capture_error_mode)

    capture_begin._relaxed_patched = True
    cls.capture_begin = capture_begin
    return True
