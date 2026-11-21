"""移植 fork 的 layer_list.make_layers（layer_stack 支持），并让 common.make_layers 转调。"""
import shutil

SRC = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"

src = SRC + "/srt/layers/utils/layer_list.py"
dst = DST + "/srt/layers/utils/layer_list.py"
shutil.copyfile(src, dst)
print("copied layer_list.py")

p = DST + "/srt/utils/common.py"
s = open(p).read()
if "_QFNMX_MAKE_LAYERS_DELEGATE" in s:
    print("already delegated")
    raise SystemExit(0)
s = s.replace(
    "def make_layers(\n    num_hidden_layers: int,",
    "# _QFNMX_MAKE_LAYERS_DELEGATE: 原实现保留，最终对外用 layer_list 版\n"
    "def _make_layers_legacy(\n    num_hidden_layers: int,",
    1,
)
s += '''

# _QFNMX_MAKE_LAYERS_DELEGATE
def make_layers(
    num_hidden_layers: int,
    layer_fn,
    pp_rank=None,
    pp_size=None,
    prefix: str = "",
    return_tuple: bool = False,
    offloader_kwargs=None,
    final_read=None,
    stage_facts=None,
):
    """QFNMX: 转调移植自上游的 layer_list 实现（支持 layer_stack 阶段规划）。"""
    from sglang.srt.layers.utils.layer_list import make_layers as _impl

    return _impl(
        num_hidden_layers,
        layer_fn,
        pp_rank=pp_rank,
        pp_size=pp_size,
        prefix=prefix,
        return_tuple=return_tuple,
        offloader_kwargs=offloader_kwargs,
        final_read=final_read,
        stage_facts=stage_facts,
    )
'''
open(p, "w").write(s)
import ast
ast.parse(s)
print("common.make_layers delegated")
