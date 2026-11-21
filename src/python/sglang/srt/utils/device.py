"""QFNMX 兼容层：fork 的 srt.utils.device -> MUSA 0.5.16 既有实现。

仅为移植 qwen4 闭包提供同名的少量函数，其余属性转发到 srt.utils.common。
"""
import torch

from sglang.srt.utils import common as _c


def is_cuda() -> bool:
    return _c.is_cuda()


def is_cuda_alike() -> bool:
    return _c.is_cuda_alike()


def is_hip() -> bool:
    fn = getattr(_c, "is_hip", None)
    return bool(fn()) if fn else False


def is_musa() -> bool:
    fn = getattr(_c, "is_musa", None)
    return bool(fn()) if fn else False


def get_cuda_version():
    return getattr(torch.version, "cuda", None)


def is_sm120_supported() -> bool:
    return False


def __getattr__(name):
    return getattr(_c, name)


def is_gfx1250_supported():
    """
    Returns whether the current platform is AMD RDNA4 (gfx1250).
    """
    if is_hip():
        gcn_arch = torch.cuda.get_device_properties(0).gcnArchName
        return any(gfx in gcn_arch for gfx in ["gfx1250"])
    else:
        return False
