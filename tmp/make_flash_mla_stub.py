"""在 /opt/py52 造一个 flash_mla 占位模块：让 import 通过，真正调用时报错并提示。"""
import os
root = "/opt/py52/flash_mla"
os.makedirs(root, exist_ok=True)
open(os.path.join(root, "__init__.py"), "w").write('''"""FlashMLA 占位实现（本机 MUSA 无此库）。仅供 import；调用即报错。"""


class FlashMLASchedMeta:  # noqa: D401
    def __init__(self, *a, **kw):
        raise NotImplementedError("FlashMLA is not available on MUSA (stub)")


def _unavailable(*a, **kw):
    raise NotImplementedError(
        "flash_mla is not available on MUSA; this code path needs a MUSA kernel"
    )


fused_norm_rope_attn_rope_cast = _unavailable
flash_mla_with_kvcache = _unavailable
get_mla_metadata = _unavailable
get_mla_decoding_metadata = _unavailable
''')
open(os.path.join(root, "flash_mla_interface.py"), "w").write('''"""占位：与 flash_mla.flash_mla_interface 对齐。"""

from flash_mla import FlashMLASchedMeta  # noqa: F401
from flash_mla import _unavailable, flash_mla_with_kvcache, get_mla_metadata  # noqa: F401

get_mla_decoding_metadata = _unavailable
''')
print("stub written")
