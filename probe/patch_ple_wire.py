"""PLE 接线：MambaPool slot 兄弟状态 + HybridReqToTokenPool 创建 ngram_pool + layer_router 桩。"""
import ast
import re

MP = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
KC = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"

# ---------- 1) memory_pool.py ----------
s = open(MP).read()
if "QFNMX_PLE_WIRE" not in s:
    # 1a) MambaPool: 在 clear_slots 前插入 register_slot_state + 类属性
    lines = s.splitlines()
    idx = None
    for i, l in enumerate(lines):
        if l.strip().startswith("def clear_slots("):
            idx = i
            break
    assert idx is not None, "clear_slots anchor"
    indent = " " * (len(lines[idx]) - len(lines[idx].lstrip()))
    block = [
        f"{indent}# QFNMX_PLE_WIRE: slot 生命周期的兄弟状态（PLE n-gram / short-conv）",
        f"{indent}_slot_siblings = ()",
        "",
        f"{indent}def register_slot_state(self, state) -> None:",
        f'{indent}    """QFNMX: 让侧状态随 mamba 槽位的清空/复制一起维护。"""',
        f"{indent}    self._slot_siblings = [*self._slot_siblings, state]",
        "",
        f"{indent}def _clear_slot_siblings(self, indices) -> None:",
        f"{indent}    for _sib in self._slot_siblings:",
        f"{indent}        _ctx = getattr(_sib, 'context', None)",
        f"{indent}        if _ctx is not None:",
        f"{indent}            _ctx[indices] = _sib.eos_token_id",
        "",
    ]
    lines[idx:idx] = block
    s = "\n".join(lines) + "\n"

    # 1b) clear_slots 末尾调用兄弟清理：在 fused 分支与普通分支都加
    s = s.replace(
        """            temporal = self.mamba_cache.temporal
            if temporal.numel() > 0:
                temporal[:, indices] = 0
            return""",
        """            temporal = self.mamba_cache.temporal
            if temporal.numel() > 0:
                temporal[:, indices] = 0
            self._clear_slot_siblings(indices)
            return""",
        1,
    )
    open(MP, "w").write(s)
    ast.parse(s)
    print("memory_pool: slot siblings + clear hook added")
else:
    print("memory_pool: already")

# ---------- 2) HybridReqToTokenPool: 创建 ngram_pool + layer_router ----------
s = open(MP).read()
if "QFNMX_PLE_POOL" not in s:
    # 2a) 构造参数
    old_sig = """        enable_gdn_replayssm_spec: bool = False,
    ):"""
    new_sig = """        enable_gdn_replayssm_spec: bool = False,
        ple_ngram_size: Optional[int] = None,
        ple_ngram_eos_token_id: Optional[int] = None,
    ):"""
    assert old_sig in s, "sig anchor"
    s = s.replace(old_sig, new_sig, 1)

    # 2b) 在 _init_mamba_pool(...) 之后创建
    old_call = """        self._init_mamba_pool(
            mamba_size=mamba_size,"""
    # 找到 _init_mamba_pool 调用结束（同缩进的 ")" 行）
    lines = s.splitlines()
    start = None
    for i, l in enumerate(lines):
        if l.strip() == "self._init_mamba_pool(":
            start = i
            break
    assert start is not None, "init_mamba_pool anchor"
    indent = re.match(r"\s*", lines[start]).group(0)
    end = None
    for j in range(start + 1, len(lines)):
        if lines[j].strip() == ")" and re.match(r"\s*", lines[j]).group(0) == indent:
            end = j
            break
    assert end is not None, "init_mamba_pool close"
    block = [
        "",
        f"{indent}# QFNMX_PLE_POOL: PLE 的 n-gram 上下文状态（GPU 常驻）",
        f"{indent}self.ngram_pool = None",
        f"{indent}self.ple_ngram_size = ple_ngram_size",
        f"{indent}if ple_ngram_size:",
        f"{indent}    from sglang.srt.mem_cache.ple_state_pool import NGramPool",
        "",
        f"{indent}    self.ngram_pool = NGramPool(",
        f"{indent}        size=mamba_size,",
        f"{indent}        context_len=int(ple_ngram_size) - 1,",
        f"{indent}        eos_token_id=int(ple_ngram_eos_token_id or 0),",
        f"{indent}        device=device,",
        f"{indent}        enable_memory_saver=enable_memory_saver,",
        f"{indent}    )",
        f"{indent}    if self.ngram_pool.enabled:",
        f"{indent}        self.mamba_pool.register_slot_state(self.ngram_pool)",
        f"{indent}self.layer_router = _QfnmxLayerRouter(self)",
    ]
    lines[end + 1 : end + 1] = block
    s = "\n".join(lines) + "\n"

    # 2c) router 桩类（放在 HybridReqToTokenPool 之前）
    router_cls = '''
class _QfnmxLayerRouter:
    """QFNMX_PLE_POOL: 最小 router —— PLE 的 n-gram 上下文直接读 GPU 常驻池。"""

    def __init__(self, pool) -> None:
        self._pool = pool

    def wait_for_part(self, part) -> None:
        """无 host load-back，无需等待。"""
        return None

    def part_view(self, part):
        return getattr(self._pool, "ngram_pool", None)


'''
    k = s.index("class HybridReqToTokenPool(")
    s = s[:k] + router_cls.lstrip("\n") + s[k:]
    open(MP, "w").write(s)
    ast.parse(s)
    print("memory_pool: ngram pool + layer_router added")
else:
    print("memory_pool: pool already")

# ---------- 3) 调用点传参 ----------
s = open(KC).read()
if "QFNMX_PLE_POOL" not in s:
    old = """            enable_mamba_extra_buffer=self.server_args.enable_mamba_extra_buffer(),"""
    new = """            # QFNMX_PLE_POOL
            ple_ngram_size=getattr(
                self.model_config.hf_config, "ple_ngram_size", None
            ),
            ple_ngram_eos_token_id=getattr(
                self.model_config.hf_config, "ple_ngram_eos_token_id", None
            ),
            enable_mamba_extra_buffer=self.server_args.enable_mamba_extra_buffer(),"""
    assert old in s, "kc anchor"
    s = s.replace(old, new, 1)
    open(KC, "w").write(s)
    ast.parse(s)
    print("kv_cache_configurator: ple kwargs added")
else:
    print("kv_cache_configurator: already")
