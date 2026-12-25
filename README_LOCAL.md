# 本地权威工作区（最高原则：本地是唯一真源）

远程主机上的运行目录（如 `worker32093` 上的 `sgl-musa-0516`、A100 上的 `~/lvllm/xiaotu-sglang`）只是**构建/运行沙盒**；任何源码改动都先落本地。

```
cuda/           NVIDIA CUDA 后端（a100/ 含 deploy_a100.py 与 docker/，sm120/，thor/，xiaotu_sglang_cuda/）
musa/           摩尔线程 MUSA 后端（src/ 移植层权威源码、tools/ 含 rc.py/put.py/deploy.py、patches/、m1000/、probe/、scripts/）
common/         跨后端共享补丁器（patches/）与前置网关/路由（deploy/）
tests/          全仓库离线单元测试（覆盖 cuda / musa / common）
dev-docs/       报告、设计文档、协议引用与总结（SUMMARY_2026-11-21.md、A100_TIERED_SPARSE_KV_DESIGN_AND_PLAN.md 等）
build/          下载与临时产物（gitignore）
```

流程：
- MUSA：改 `musa/` → `git commit` → `python3 musa/tools/deploy.py` → 远端验证 → 结果写 `dev-docs/`。
- CUDA（A100）：改 `cuda/a100/` → 离线单测与 `--check` → `git commit` → `python3 cuda/a100/deploy_a100.py` → 远端验证 → 结果写 `dev-docs/`。
