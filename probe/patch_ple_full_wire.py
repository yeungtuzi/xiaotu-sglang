"""PLE 完整接线：short-conv 池 + ngram 池 + router 按 part 分派。"""
import ast
import re

MP = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
KC = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"

# ============ 1) memory_pool.py：替换 router 类 ============
s = open(MP).read()
if "QFNMX_ROUTER_FULL" not in s:
    start = s.index("class _QfnmxLayerRouter:")
    end = s.index("class HybridReqToTokenPool(")
    router = '''class _QfnmxKVLayerView:
    """QFNMX_ROUTER_FULL: GPU 常驻 KV 的 layer 视图（无 host tier）。"""

    def __init__(self, pool, layer_id) -> None:
        self.pool = pool
        self.layer_id = layer_id
        self.view = self

    def key(self):
        return self.pool.get_key_buffer(self.layer_id)

    def value(self):
        return self.pool.get_value_buffer(self.layer_id)


class _QfnmxPartView:
    """QFNMX_ROUTER_FULL: 侧状态（short-conv）的 layer 视图。"""

    def __init__(self, view, layer_id) -> None:
        self.view = view
        self.view_layer_id = layer_id


class _QfnmxLayerRouter:
    """QFNMX_ROUTER_FULL: 最小 router —— 各 part 直接读 GPU 常驻池。"""

    def __init__(self, pool) -> None:
        self._pool = pool
        self._ngram = getattr(pool, "ngram_pool", None)
        self._short_conv = getattr(pool, "short_conv_pool", None)

    def wait_for_part(self, part) -> None:
        return None

    def part_view(self, part):
        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

        if part == SHORT_CONV_PART:
            return self._short_conv
        if part == NGRAM_PART:
            return self._ngram
        if self._ngram is not None:
            return self._ngram
        return getattr(self._pool, "ngram_pool", None)

    def read(self, layer_id, part=None):
        from sglang.srt.mem_cache.ple_state_pool import SHORT_CONV_PART

        if part == SHORT_CONV_PART:
            return _QfnmxPartView(self._short_conv, layer_id)
        return _QfnmxKVLayerView(self._pool, layer_id)


'''
    s = s[:start] + router + s[end:]
    open(MP, "w").write(s)
    ast.parse(s)
    print("router rewritten")
else:
    print("router already")

# ============ 2) memory_pool.py：short-conv 池创建 + 参数 ============
s = open(MP).read()
if "QFNMX_SHORTCONV_POOL" not in s:
    old_sig = """        ple_ngram_size: Optional[int] = None,  # QFNMX_PLE_SIG
        ple_ngram_eos_token_id: Optional[int] = None,
    ):"""
    new_sig = """        ple_ngram_size: Optional[int] = None,  # QFNMX_PLE_SIG
        ple_ngram_eos_token_id: Optional[int] = None,
        # QFNMX_SHORTCONV_POOL
        ngram_context_len: Optional[int] = None,
        ngram_eos_token_id: Optional[int] = None,
        short_conv_layer_ids: Optional[List[int]] = None,
        short_conv_state_shape: Optional[tuple] = None,
    ):"""
    assert old_sig in s, "sig"
    s = s.replace(old_sig, new_sig, 1)

    # 在 ngram 创建块前插入 short-conv 创建
    anchor = """        # QFNMX_PLE_POOL: PLE 的 n-gram 上下文状态（GPU 常驻）"""
    block = """        # QFNMX_SHORTCONV_POOL: PLE 的 short-conv 状态（GPU 常驻）
        self.short_conv_pool = None
        if short_conv_layer_ids:
            from sglang.srt.mem_cache.ple_state_pool import ShortConvPool

            self.short_conv_pool = ShortConvPool(
                size=mamba_size,
                state_shape=short_conv_state_shape,
                layer_ids=list(short_conv_layer_ids),
                dtype=torch.bfloat16,
                device=device,
                enable_memory_saver=enable_memory_saver,
            )
            if self.short_conv_pool.enabled:
                self.mamba_pool.register_slot_state(self.short_conv_pool)

""" + anchor
    assert anchor in s, "ngram anchor"
    s = s.replace(anchor, block, 1)

    # ngram 池用显式参数优先
    s = s.replace(
        """        if ple_ngram_size is None:
            _env_n = int(_os_penv.environ.get("QFNMX_PLE_NGRAM", "0") or 0)
            ple_ngram_size = _env_n or None""",
        """        if ple_ngram_size is None:
            ple_ngram_size = ngram_context_len or None
        if ple_ngram_size is None:
            _env_n = int(_os_penv.environ.get("QFNMX_PLE_NGRAM", "0") or 0)
            ple_ngram_size = _env_n or None""",
        1,
    )
    s = s.replace(
        """        if ple_ngram_eos_token_id is None:
            ple_ngram_eos_token_id = int(""",
        """        if ple_ngram_eos_token_id is None:
            ple_ngram_eos_token_id = ngram_eos_token_id
        if ple_ngram_eos_token_id is None:
            ple_ngram_eos_token_id = int(""",
        1,
    )
    open(MP, "w").write(s)
    ast.parse(s)
    print("short-conv pool added")
else:
    print("short-conv already")

# ============ 3) configurator：传 short-conv/ngram 参数 ============
s = open(KC).read()
if "QFNMX_PLE_KWARGS" not in s:
    old = """            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),"""
    new = """            # QFNMX_PLE_KWARGS
            **self._qfnmx_ple_pool_kwargs(),
            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),"""
    assert old in s, "kw"
    s = s.replace(old, new, 1)

    helper = '''    def _qfnmx_ple_pool_kwargs(self) -> dict:
        """QFNMX_PLE_KWARGS: 从 Qwen4ExpTextConfig 取 PLE 侧状态参数。"""
        from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig

        cfg = self.mambaish_config
        if not isinstance(cfg, Qwen4ExpTextConfig):
            return {}
        try:
            short_ids = [
                i
                for i in cfg.short_conv_layer_ids
                if self.layer_info.start_layer <= i < self.layer_info.end_layer
            ]
        except Exception:
            short_ids = []
        return {
            "short_conv_layer_ids": short_ids,
            "short_conv_state_shape": (
                cfg.short_conv_state_shape if short_ids else None
            ),
            "ngram_context_len": cfg.ngram_context_len if short_ids else 0,
            "ngram_eos_token_id": int(cfg.eos_token_id),
        }

'''
    # 插到 _build_hybrid_req_pool 之前
    k = s.index("    def _build_hybrid_req_pool(")
    s = s[:k] + helper + s[k:]
    open(KC, "w").write(s)
    ast.parse(s)
    print("configurator kwargs added")
else:
    print("configurator already")
