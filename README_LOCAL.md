# 本地权威工作区（最高原则：本地是唯一真源）

远程 `worker32093` 上的 `sgl-musa-0516` 只是**构建/运行沙盒**；任何源码改动都先落本地。

```
src/            移植层权威源码（= 远程 python/sglang 下相对 base 0becf8ba8 的 506 个新增/修改文件）
tools/          rc.py / put.py / deploy.py（全部走同一条持久 SSH 会话）
dev-docs/       报告与总结（SUMMARY_2026-11-21.md 是接手入口）
probe/ scripts/ patches/ notes/   历史资产（只读参考）
build/          下载与临时产物（gitignore）
```

流程：改 `src/` → `git commit` → `python3 tools/deploy.py` → 远端验证 → 结果写 `dev-docs/`。
