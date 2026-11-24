# 参考实现：vLLM 的可移植 Triton sparse-MLA 内核

**来源**：`xiaotu-llm` 仓库的 `patches/upstream/pr3-sm80-port.patch`（DSv4 在 SM80 上的移植补丁），
其中以新文件形式加入了 `vllm/v1/attention/backends/mla/sparse_mla_kernels.py`（3517 行，23 个 Triton 内核）
与 `sparse_mla_env.py`（119 行）。

**许可证**：Apache-2.0（文件头保留 SPDX 标识，未改动内容）。

**为什么放在这里**：ds41f 在 MUSA 上缺 FlashMLA，而 qsa 树的 DSv4 注意力完全绑定 flash_mla。
这套内核是**平台无关的 Triton**（原本为 Ampere/Ada 写），结构上正是我们要的：
- 预填：`accumulate_indexed_sparse_mla_attention_chunk(q, kv_flat, indices, lens, scale, max_score, denom, acc)`
- 解码：`accumulate_fp8ds_paged_sparse_mla_attention_chunk_multihead(...)`（fp8 KV + 分块量化 scale + 分页 block_table）
- 合并：`merge_two_sparse_mla_subsets_with_sink` / `finish_materialized_sparse_mla_scores_with_sink`

接口是"在线 softmax 状态累加"式（`max_score/denom/acc` 由调用方持有），
因此**不依赖具体 KV cache 布局**——我们自己按需 gather 出 `kv_flat` 即可对接。

**状态**：仅作为移植参考随仓库保存；尚未接入 sglang 的 DSv4 后端。
