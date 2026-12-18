# xiaotu-sglang 安装与复现指南

本文说明 `xiaotu-sglang` 的仓库结构、前置依赖，以及在 **MUSA 5.2（摩尔线程 MTT S5000）** 上构建与运行 **案例一（`qfn-mxfp4` TP=2 全 GPU）** 与 **案例二（`ds41f` TP=1 GPU+CPU 混合）** 的完整步骤。

---

## 0. 常见问题：能否独立 clone 执行？`xiaotu-moe` 在哪里？

1. **能否仅 `git clone` 本仓库就独立运行？**
   - **目前还不能直接单独运行，需从上游 `sglang-musa` + MUSA 5.2 运行环境做起。**
   - 原因：本仓库当前采用**增量移植层**组织方式（非完整 SGLang 上游仓库镜像）：
     - `src/python/` 仅包含相对上游 `sglang-musa`（基线 `0becf8ba8`）新增/修改的约 517 个 Python/JIT 文件（完整树约 3,100+ `.py` 文件）；
     - `patches/qfn_tp2_mtp_adaptive_2026-12-03.patch` 包含针对 MUSA 5.2 栈的最新 TP=2 / MTP / FP8 IMA / BS 自适应运行时补丁；
     - `patches/qfn_vl_2026-12-04.patch` 包含 Qwen3.8-Flash-Next BF16 视觉塔权重加载、M-RoPE 与 `QwenVLImageProcessor` 多模态补丁，配套 `--reasoning-parser qwen3 --tool-call-parser qwen3_coder --mm-attention-backend sdpa`；
     - `probe/*.mu`、`dev-docs/repro/ar_cpp/*.mu` 与 `tools/csrc/*.mu` 包含自研 MP31 原生 MUSA `.so` 算子源码；
     - 完整上游与运行时镜像体积较大，依赖上游 `sglang-musa` 源码树与厂商 `torch_musa` 基础镜像。

2. **案例二引用的 `xiaotu-moe` 引擎如何包含在本项目中？**
   - **现状（外置兄弟仓库 + 运行期 `import`）**：本仓库**未通过 `git submodule` 或源码目录直接内嵌 `xiaotu-moe`**。
     - **案例一（`qfn-mxfp4` TP=2 全驻留 GPU）不依赖 `xiaotu-moe`**，全部专家权重与计算在 GPU 上执行（自研 [`probe/mp31_mxfp4_moe_v4.mu`](probe/mp31_mxfp4_moe_v4.mu)）。
     - **案例二（`ds41f` GPU+CPU 混合）** 由 [`tools/qfnmx_cpu_moe.py`](tools/qfnmx_cpu_moe.py) 在运行时通过 `import xiaotu_moe` 加载 CPU 计算引擎（启动脚本默认从 `/h/xtu` 等 `PYTHONPATH` 路径导入，源码位于同作者仓库 [Xiaotu-LLM](https://github.com/yeungtuzi/Xiaotu-LLM)）。
   - **后续如需单仓库自包含**：可将 `Xiaotu-LLM` 以 `git submodule`（如 `third_party/xiaotu-llm`）挂载，或在 `tools/run_milestone_*.sh` 启动前打包成独立 `.whl` 安装进镜像站点包目录（参考[第 5 节](#5-编译并接入-xiaotu-moe案例二需要)）。

---

## 1. 硬件与基础软件栈

| 组件 | 版本 / 要求 | 说明 |
|---|---|---|
| GPU 与驱动 | 摩尔线程 MTT S5000（80 GiB, arch `mp_31`），MUSA 5.2.0 + MCCL 2.4.0 + muDNN 3.4 | `nvidia-smi` 不可用，使用 `mthreads-gmi` 查看显存与进程 |
| CPU（案例二用） | x86_64（推荐支持 AVX-512 BF16/VBMI，例如 AMD EPYC 9T34 Zen 4） | 全核绑定；`XIAOTU_MOE_SHARD_HUGEPAGE`（`0` vs `1`）及 `XIAOTU_MOE_SPIN_IDLE_US` / `THREADS` 需按硬件实测标定（例如 A100+EPYC 9654 实测 `SHARD_HUGEPAGE=0` 与 `SPIN_IDLE_US=2000` 更优），详见 [`dev-docs/HARDWARE_TUNING_GUIDE.md`](dev-docs/HARDWARE_TUNING_GUIDE.md) |
| 基础容器 / Python | `python 3.10`，`torch 2.11.0.post2+musa5.2.0` + `torch_musa 2.11` | **切勿用 PyPI `torch 2.11` 覆盖镜像内 torch**（PyPI wheel 不再导出 `handle_torch_function`，会导致 `torch_musa` 缺符号加载失败） |
| 关键 Python 依赖 | `transformers==5.6.0`、`numpy==1.26.4`、`triton`（MUSA 5.2 适配版） | 其余缺失纯 Python 包可按 `tools/install_deps_52.sh` 循环补齐 |

---

## 2. 组装 SGLang 源码树与补丁

假设容器内上游 `sglang-musa` 根目录为 `$SGL_ROOT`（例如 `/h/sgl-musa-0516`），本仓库克隆在 `$XIAOTU_SGLANG`：

```bash
export SGL_ROOT=/h/sgl-musa-0516
export XIAOTU_SGLANG=/path/to/xiaotu-sglang

# 1) 叠加增量移植层 src/ 到上游 sglang-musa/python 之上
rsync -av "$XIAOTU_SGLANG/src/python/" "$SGL_ROOT/python/"

# 2) 应用 TP=2 + MTP + FP8 num_stages=1 IMA 修复 + BS 自适应 runtime 补丁
git -C "$SGL_ROOT" apply "$XIAOTU_SGLANG/patches/qfn_tp2_mtp_adaptive_2026-12-03.patch" \
  || patch -d "$SGL_ROOT" -p1 < "$XIAOTU_SGLANG/patches/qfn_tp2_mtp_adaptive_2026-12-03.patch"

# 2b) 应用 Qwen3.8-Flash-Next BF16 视觉塔、M-RoPE 与多模态处理器补丁（启用视觉推理）
git -C "$SGL_ROOT" apply "$XIAOTU_SGLANG/patches/qfn_vl_2026-12-04.patch" \
  || patch -d "$SGL_ROOT" -p1 < "$XIAOTU_SGLANG/patches/qfn_vl_2026-12-04.patch"

# 2c) 应用 MUSA S5000 W8A8 Block-[128,128] FP8 Triton 默认回退优化（src/python 内的 MTT_S5000 JSON 已在步骤 1 自动覆盖）
git -C "$SGL_ROOT" apply "$XIAOTU_SGLANG/patches/musa_s5000_fp8_triton_default_2026-12-10.patch" \
  || patch -d "$SGL_ROOT" -p1 < "$XIAOTU_SGLANG/patches/musa_s5000_fp8_triton_default_2026-12-10.patch"

# 2d) 修复 TritonAttnBackend 投机验证 cuda_graph_custom_mask 在 bs == max_bs 时缺少 + num_draft_tokens 的越界崩溃
git -C "$SGL_ROOT" apply "$XIAOTU_SGLANG/patches/musa_triton_verify_custom_mask_2026-12-10.patch" \
  || patch -d "$SGL_ROOT" -p1 < "$XIAOTU_SGLANG/patches/musa_triton_verify_custom_mask_2026-12-10.patch"

# 2e) 应用通用 DeepSeek-V4.1-Flash-1214 编码层防注入与多模态补丁（架构无关）
python3 "$XIAOTU_SGLANG/tools/patch_dsv41_encoding_1214.py" --sglang-root "$SGL_ROOT/python/sglang"

# 2f) 应用通用 Qwen4 thinking / reasoning_effort 请求规范化补丁（架构无关）
python3 "$XIAOTU_SGLANG/tools/patch_qwen4_serving_chat.py" --sglang-root "$SGL_ROOT/python/sglang"

# 2g) 应用通用 DeepSeek-V4.1-Flash 输出侧 rank-2 编辑能力补丁（架构无关；运行时由 XTS_DS41F_OUTPUT_EDIT_PATH 控制）
python3 "$XIAOTU_SGLANG/tools/patch_dsv41_output_edit.py" --sglang-root "$SGL_ROOT/python/sglang" --allow-missing-target

# 2h) 默认启用权重加载后释放 OS 页缓存，避免大模型分片占满加载卡所属 NUMA 节点内存（可用 --no-weight-loader-drop-cache-after-load 关闭）
python3 "$XIAOTU_SGLANG/tools/patch_drop_cache_default.py" --sglang-root "$SGL_ROOT/python/sglang" --allow-missing-target

# 3)（可选依赖缺失即跳过）当镜像缺少 mate / flash_attn_interface / deep_gemm / compressed_tensors 时执行
python3.10 "$XIAOTU_SGLANG/tools/patch_optional_generic.py" "$SGL_ROOT/python/sglang"
python3.10 "$XIAOTU_SGLANG/tools/patch_optional_ct.py"      "$SGL_ROOT/python/sglang"

# 4) 放入运行时需要的工具与配置
cp "$XIAOTU_SGLANG/tools/qfn_tp2_adaptive_mtp.json" /h/qfn_tp2_adaptive_mtp.json
```

环境变量导出模板（容器内启动前执行）：

```bash
export MUSA_HOME=/opt/musa52/musa
export PATH="$MUSA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib"
export PYTHONPATH="/opt/py52:$SGL_ROOT/python"
export QFNMX_SO_DIR=/h/musa52_so
export QFNMX_FP8_GEMV_MAXM=2  # M=1,2 走 libmp31_fp8_gemv.so；M>=3 切至已调优 Triton Block-FP8
```

如需针对新 FP8 模型形状生成 `MTT_S5000` Triton 配置，可运行 `python3.10 "$XIAOTU_SGLANG/tools/tune_fp8_triton_s5000.py" --shapes N1xK1 ...`（详见 [`dev-docs/MUSA_S5000_FP8_TRITON_TUNING_2026-12-10.md`](dev-docs/MUSA_S5000_FP8_TRITON_TUNING_2026-12-10.md)）。

如缺少纯 Python 运行依赖，可参考 [`tools/install_deps_52.sh`](tools/install_deps_52.sh) 自动逐个安装到 `/opt/py52`（注意使用 `--no-deps` 或避免覆盖 `torch`）。

---

## 3. 编译 MP31 原生 MUSA `.so` 算子库

进入 `$XIAOTU_SGLANG` 将 MP31 `.mu` 源码编译至 `QFNMX_SO_DIR`（默认 `/h/musa52_so`）：

```bash
mkdir -p /h/musa52_so

# 案例一 + 通用 MP31 MUSA 加速核
mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
  "$XIAOTU_SGLANG/probe/mp31_fp8_gemv.mu" \
  -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -lmusart -lmusa \
  -o /h/musa52_so/libmp31_fp8_gemv.so

mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
  "$XIAOTU_SGLANG/probe/mp31_bf16_gemv.mu" \
  -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -lmusart -lmusa \
  -o /h/musa52_so/libmp31_bf16_gemv.so

mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
  "$XIAOTU_SGLANG/probe/mp31_hc_fused.mu" \
  -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -lmusart -lmusa \
  -o /h/musa52_so/libmp31_hc_fused.so

mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
  "$XIAOTU_SGLANG/probe/mp31_mxfp4_moe_v4.mu" \
  -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -lmusart -lmusa \
  -o /h/musa52_so/libmp31_mxfp4_moe_v4.so

# MCCL 2.4.0 设备端 Push-Write LSA All-Reduce（需链接 libmccl）
mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
  -I"$MUSA_HOME/include" -I/opt/musa52/include \
  "$XIAOTU_SGLANG/probe/qfnmx_lsa_ar.mu" \
  -L"$MUSA_HOME/lib" -L/opt/musa52/lib -Wl,-rpath,"$MUSA_HOME/lib:/opt/musa52/lib" \
  -lmccl -lmusart -lmusa \
  -o /h/musa52_so/libqfnmx_lsa_ar.so

# 若启用 GDN conv / empty / old hc / old moe / qsa2 等基础库，一并编译 dev-docs/repro/ar_cpp/*.mu
for name in empty gdn_conv hc moe qsa2; do
  mcc -O3 -std=c++17 -fPIC -shared --offload-arch=mp_31 \
    "$XIAOTU_SGLANG/dev-docs/repro/ar_cpp/qfnmx_${name}.mu" \
    -L"$MUSA_HOME/lib" -Wl,-rpath,"$MUSA_HOME/lib" -lmusart -lmusa \
    -o "/h/musa52_so/libqfnmx_${name}.so"
done
```

若运行案例二（`ds41f`），还需编译 `tools/csrc/` 下的 Prefill FP8 GEMM 与 MXFP4 热池核：

```bash
bash "$XIAOTU_SGLANG/tools/build_mp31_fp8_gemm.sh"  "$SGL_ROOT/python/sglang/srt/layers/moe/_mp31_fp8_block_gemm.so"
bash "$XIAOTU_SGLANG/tools/build_mp31_mxfp4_moe.sh" "$SGL_ROOT/python/sglang/srt/layers/moe/_mp31_mxfp4_moe.so" "$XIAOTU_SGLANG/tools/csrc/mp31_mxfp4_moe.mu"
```

---

## 4. 启动与验证案例一（`qfn-mxfp4` TP=2 全驻留 GPU）

1. **BS 自适应 MTP 模式（推荐，兼容单流至 `bs=256`）**：
   ```bash
   bash "$XIAOTU_SGLANG/tools/run52_qfn_w4_tp2_mtp_adaptive.sh"
   ```
   策略由 [`tools/qfn_tp2_adaptive_mtp.json`](tools/qfn_tp2_adaptive_mtp.json) 控制：
   `bs < 16` 使用 `steps=3`；`16 <= bs < 48` 使用 `steps=1`；`bs >= 48` 动态切回 `steps=0`（原地 GDN 解码 + 跳过 `draft_extend`）。

2. **纯非 MTP 模式（对比基线）**：
   ```bash
   bash "$XIAOTU_SGLANG/tools/run52_qfn_w4_tp2_nomtp.sh"
   ```

3. **正确性与吞吐验证**（长上下文可用 `tools/gen_ids.py` 生成 20K `ids_20k.json`）：
   ```bash
   python3.10 "$XIAOTU_SGLANG/tools/ruler.py"    --ids "$XIAOTU_SGLANG/data/ids_src.json" --len 51 60 --port 31004
   python3.10 "$XIAOTU_SGLANG/tools/semgate.py"  --ids "$XIAOTU_SGLANG/data/ids_src.json" --n 512 --maxnew 96 --port 31004
   python3.10 "$XIAOTU_SGLANG/tools/bench.py"    31004 /h/ids_20k.json --n 16384 --new 1 --runs 5 --warmup 1
   python3.10 "$XIAOTU_SGLANG/tools/bench_bs.py" 31004 "$XIAOTU_SGLANG/data/ids_src.json" --n 512 --new 128 --base 64 --bs 1 8 16 32 64 128 192 256
   ```

---

## 5. 编译并接入 `xiaotu-moe`（仅案例二需要）

案例二（[`tools/run_milestone_d.sh`](tools/run_milestone_d.sh) + [`tools/qfnmx_cpu_moe.py`](tools/qfnmx_cpu_moe.py)）通过 `import xiaotu_moe` 调用 CPU AVX-512 packed4 MoE 计算引擎。

1. **克隆 `Xiaotu-LLM` 仓库**（建议放在 `/h/xiaotu-llm`）：
   ```bash
   git clone https://github.com/yeungtuzi/Xiaotu-LLM.git /h/xiaotu-llm
   ```
2. **构建 `xiaotu_moe` C++ 扩展**（MUSA 环境无 CUDA，必须传 `XIAOTU_MOE_MUSA=1` / `NO_CUDA=1`）：
   ```bash
   cd /h/xiaotu-llm
   XIAOTU_MOE_MUSA=1 NO_CUDA=1 \
     PYTHON=python3.10 \
     PYBIND11_INC=/opt/py52/torch/include \
     ONLY="avx512_bf16_vbmi avx512_bf16_vbmi_mr4nr4" \
     MTUNE=znver4 \
     bash scripts/build_engine_variants.sh
   ```
   > **Zen 4（AMD EPYC 9T34）编译器优化说明**：
   > 如宿主机已安装 **`gcc/g++ 16`**（可通过 conda/micromamba 提供 `g++-16`，并带 `-static-libstdc++ -static-libgcc` 运行库兼容容器 GLIBC），推荐指定 `CXX=g++-16`（脚本 `build_engine_variants.sh` 会自动探测 `g++-16`）并在仅构建单一变体 `ONLY=avx512_bf16_vbmi_mr4nr4` 时使用 `EXTRA_FLAGS="-march=znver4"`（注意不要对通用 `scalar/avx2` 兜底变体加 `-march=znver4`）。`Xiaotu-LLM` 实测该组合可为 CPU MoE 计算带来约 **~3%** 的额外性能收益。
3. **让 SGLang 容器可见并启动案例二**：
   ```bash
   mkdir -p /h/xtu
   ln -sf /h/xiaotu-llm/xiaotu_moe /h/xtu/xiaotu_moe
   PYTHONPATH="/h/xtu:$PYTHONPATH" python3.10 -c "import xiaotu_moe; print(xiaotu_moe.__variant__)"
   bash "$XIAOTU_SGLANG/tools/run_milestone_d.sh"
   ```
