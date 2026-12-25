# 零基础 Colab RTX PRO 6000 上手指南（Qwen3.8-Flash-Next-NVFP4 混合推理 + `4×256K` KV）

这份手册专门面向**第一次使用 Google Colab** 的用户，帮助你**花最少卡时（Compute Units）**，在 **RTX PRO 6000（96 GB, SM120）** 上测通 `nvidia/Qwen3.8-Flash-Next-NVFP4` 的 **GPU/CPU 整层常驻混合推理**，同时严格保证 **`4×256K`（1,048,576 tokens）KV Cache**。

---

## 0. 开卡前必看：Google AI Ultra 家庭共享权限与防烧卡时铁律

1. **先确认你的账号有没有 RTX PRO 6000 权限**
   - Google AI Ultra 附带的 Colab 权益（2,000 Compute Units/月、RTX PRO 6000 / H100 优先权限）**仅限家庭组主账号（Plan Manager）本人使用，不会共享给家庭成员**。
   - **免费自检方法（0 费用）**：打开 [Google Colab](https://colab.research.google.com)，新建笔记本 → 右上角点击「连接」旁小箭头 → **更改运行时类型**：
     - 如果能看到并选中 **RTX PRO 6000**（或 A100/H100），且「查看资源」里有可用 Compute Units，说明可以直接开测；
     - 如果只有 T4 且余额为 0，需要切换到**主账号**、购买 **Pay-As-You-Go Compute Units**，或改用其他带 RTX PRO 6000 的云端 GPU 平台（本目录所有 `.sh`/`.py` 脚本在普通云主机上同样通用，不绑死 Colab！）。
2. **防白烧卡时三条铁律**
   - **一定要先跑 1 分钟探针（Cell 1）**：RTX PRO 6000 约 **8.9 CU/小时**。先花 1 分钟看清系统 RAM（是否够放 48 GB PLE + CPU 专家层）与磁盘剩余空间（模型重 123.5 GiB，需 ≥145 GiB 盘），确认无误后再拉模型！
   - **挂载 Google Drive 缓存产物与结果**：Colab 空闲 ~90 分钟或到时会自动回收磁盘，**每次实验结果与编译好的 `xiaotu_moe` `.so` 必须落盘到 Google Drive**。
   - **测完立刻手动释放**：点右上角「运行时」→ **断开连接并删除运行时**，不要只关浏览器标签（后台计费会继续烧卡时）。

---

## 1. 为什么这套方案必须用“整层常驻混合推理”？

`nvidia/Qwen3.8-Flash-Next-NVFP4` 全模型磁盘体积 **123.53 GiB**：
- **48 层 NVFP4 路由专家**：`63.28 GiB`（**`1.318 GiB / 层`**）
- **51B PLE n-gram 词表**：`47.68 GiB`（始终卸载到 Host RAM / SSD，不占 VRAM）
- **非专家 BF16 层 + MTP FP8 层**：`10.22 + 2.35 = 12.57 GiB`
- **硬保证 `4×256K`（1,048,576 tokens）KV + Indexer + GDN 状态**：
  - **BF16 KV**：约 **`28.5 GiB`** → 全驻留 48 层共需 `~110 GiB`（96 GB 单卡装不下！）；
  - **FP8 KV**：约 **`15.5 GiB`**。

因此采用**整层常驻（无热专家池）**：
- **BF16 KV `4×256K` 档**：推荐 **32 层整层常驻 GPU**（走 SM120 原生 `sm12x_nvfp4_bf16` W4A16/W4A4，占 ~42.2 GiB），其余 **16 层卸载到 CPU**（Decode 走我们补齐了 `gk=16` 快路径的 `xiaotu_moe.MOE_NVFP4`；Prefill 走 2-slot GPU Tile-Ring + SM120 原生计算），显存稳定留有余量，严丝合缝装下 `4×256K` KV。
- **FP8 KV `4×256K` 档**：推荐 **42 层整层常驻 GPU**（6 层 CPU），作为高性能对照档。

---

## 2. 零基础操作步骤（按顺序跑 Notebook）

1. **打开 Colab 并上传 Notebook**
   - 浏览器打开 `https://colab.research.google.com`。
   - 点菜单 **文件 → 上传笔记本**，选择本目录的 `cuda/sm120/colab_rtx6000_qwen38_nvfp4.ipynb`。
2. **切换运行时到 RTX PRO 6000 + 高 RAM**
   - 点顶部菜单 **代码执行程序 → 更改运行时类型**：
     - 硬件加速器：**GPU**
     - GPU 类型：**RTX PRO 6000**（若列表可见）
     - **务必勾选「高 RAM」（High-RAM）** —— 系统 RAM 尽量 ≥ 128 GB，这样 PLE (`47.7 GiB`) 和 16 层 CPU 专家 (`~30.5 GiB`) 才能全驻内存不走慢速磁盘换页！
   - 点 **保存**，然后点击右上角 **连接**。
3. **Cell 0：挂载 Google Drive**
   - 运行第一个代码块，弹出授权窗口点允许，把 `/content/drive/MyDrive/xiaotu_sglang_results` 和缓存目录挂载好。
4. **Cell 1：运行 1 分钟硬件探针（最重要！）**
   - 会打印：GPU 型号/显存、CPU 核数与指令集（AVX-512 等）、系统可用 RAM、剩余磁盘空间、HF 下载速度，以及自动算出的 `4×256K` KV 推荐常驻层数。
   - **此时先停下核对输出**：
     - 确认盘够（剩余 `>= 145 GiB`）；
     - 看 `PLE_BACKEND` 推荐是 `pinned`（RAM 充裕）还是 `safetensors`（RAM < 100 GiB 时省内存）。
5. **Cell 2：一键装机与拉模型（约 6–12 分钟）**
   - 自动克隆 `lovedheart/sglang (qsa-on-main)`、`yeungtuzi/xiaotu-sglang`、`yeungtuzi/Xiaotu-LLM`；
   - 自动应用 SM120 混合补丁与 `xiaotu_moe` NVFP4 `gk=16` 加速补丁；
   - **只编译当前宿主机最优 CPU 指令集的单一 `.so` 变体**，并自动备份到 Google Drive（下次重开卡直接秒恢复！）；
   - 用 `hf_transfer` 高速拉取 `nvidia/Qwen3.8-Flash-Next-NVFP4`（约 3–6 分钟）。
6. **Cell 3：单层 Microbench（约 1–2 分钟）**
   - 不起全量服务，直接标定单层 CPU `MOE_NVFP4` vs GPU SM120 `run_moe_w4a16` 在 `T=1..4096` 下的毫秒耗时与 48 层理论上限，立即入账到 Drive。
7. **Cell 4：单档服务启动 + `4×256K` KV 实证校验（推荐先跑这一档！）**
   - 默认拉起 **BF16 KV `4×256K` + `RESIDENT=32` + MTP=0**；
   - 脚本会自动等待健康检查，核对日志里真实分配的 KV 池大小 **`>= 1,048,576` tokens**，跑完正确性门禁、`1K/4K/8K/16K` 冷 Prefill 和 `bs=1/2/4` 纯 Decode 吞吐，并安全关停释放显存。
8. **Cell 5：完整对比矩阵压测（按需要可选跑）**
   - 依次扫描 `BF16 (32 / 24 / 16 / 0 / 32+MTP)` 与 `FP8 (42 / 32 / 42+MTP)`，**每跑完一档立刻写盘到 Google Drive**，即使 Colab 中途断连也不丢已跑出的数据；重跑同一 Cell 会自动跳过已完成档位。
9. **Cell 6：汇总查看 + 释放运行时**
   - 打印完整 Markdown 对比表，并提醒你点 **断开连接并删除运行时** 停止计费。

---

## 3. 常见报错与自救

| 现象 | 原因 | 处置方式 |
|---|---|---|
| 找不到 RTX PRO 6000 选项 | 当前为家庭共享成员账号或配额不足 | 切家庭主账号、买 Pay-As-You-Go CU，或改用普通云端 RTX PRO 6000 机器跑 `setup_colab_rtx6000.sh` |
| `Free disk < 140 GiB` | Colab 默认根分区/数据盘空间不足 | 删除 `/root/.cache`、Sample Data 或挂载外接存储卷 |
| 启动后 Host RAM OOM | Colab 给的 RAM < 100 GiB 且开了 `pinned` PLE | 切 `export XTS_PLE_BACKEND=safetensors`（RSS 仅 ~8 GiB）或提高 `XTS_GPU_RESIDENT_LAYERS`（若用 FP8 KV 可放 42 层） |
| 显存 OOM 或 KV 不足 `1,048,576` | 常驻层数设得过高挤占 KV 池 | 下调 `XTS_GPU_RESIDENT_LAYERS`（BF16 KV 建议 `30–34`，FP8 KV 建议 `40–44`） |
