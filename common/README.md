# `common/` — 跨后端共享组件

本目录存放 NVIDIA CUDA 与摩尔线程 MUSA 共同使用的 GPU 无关补丁器与部署路由组件。

## 目录结构

| 路径 | 内容 |
|---|---|
| `patches/patch_dsv41_encoding_1214.py` | DeepSeek-V4.1-Flash-1214 编码幂等补丁器（默认解析 `musa/src/python/sglang/srt/entrypoints/openai/encoding_dsv41.py`，兼容远端 `src/python/...` 布局） |
| `patches/patch_dsv41_output_edit.py` | DS4.1 输出编辑兼容补丁器 |
| `patches/patch_qwen4_serving_chat.py` | Qwen4 `serving_chat.py` 通用补丁器 |
| `patches/patch_drop_cache_default.py` | `weight_loader_drop_cache_after_load` 默认值补丁器 |
| `deploy/gateway/` | 双上游前置网关（`gateway.py` + `start_gateway.sh`）；`c75495e` 已完成安全加固：移除 `OPEN_PATHS` 未鉴权透传、拦截原始与解码路径穿越、catch-all 代理收敛至 OpenAI 推理白名单、校验上游地址并采用 Master Key 常量时间比对 |
| `deploy/sticky_router.py` | 前缀粘性多实例路由器（Route A） |

## 调用方式

- CUDA 补丁器（`cuda/a100/patch_sglang_a100.py`、`cuda/sm120/patch_sglang_sm120_hybrid.py`、`cuda/thor/patch_thor_sm110.py`）与 MUSA 补丁器（`musa/tools/patch_sglang_qwen4_s5000.py`、`musa/m1000/build_overlay.py`）均优先从 `common/patches/` 加载上述 4 个补丁器，并保留旧路径回退以兼容远端既有部署目录。
- 单元测试见 [`tests/test_dsv41_encoding_1214.py`](../tests/test_dsv41_encoding_1214.py)、[`tests/test_dsv41_output_edit.py`](../tests/test_dsv41_output_edit.py)、[`tests/test_qwen4_serving_chat.py`](../tests/test_qwen4_serving_chat.py)、[`tests/test_gateway_security.py`](../tests/test_gateway_security.py)（15/15 离线 ASGI 安全测试）、[`tests/test_sticky_router_and_numa.py`](../tests/test_sticky_router_and_numa.py)。
