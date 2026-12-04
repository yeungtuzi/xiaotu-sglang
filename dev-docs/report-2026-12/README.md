# xiaotu-sglang 技术报告 · 2026-12

单文件、可离线打开的 16:9 演示式技术报告，记录 `xiaotu-sglang`（基于 **sglang-musa** 的 SGLang fork，
基线 `0becf8ba8`，相对上游约 517 个新增/修改文件）在 **摩尔线程 MTT S5000** 上补齐推理通路的
全部工程结论：零分配图捕获、对称窗口单发归约、MXFP4 与 FP8 数值通路、GPU/CPU 双算力域并行解码，
并附三条部署形态的实测数据与测量口径。

**交付物**：`index.html`（自包含，无外部依赖，双击即开）。
**数据基线**：项目 `README.md`（2026-12-03）与 `dev-docs/` 各专项报告；逐页脚注给出 `文件:行` 出处。
**撰写署名**：本文档的撰写、排版与全部版式校验，由运行在 MUSA（MTT S5000）之上的
**Qwen3.8-Flash-Next** 独立完成；性能数字取自项目既有实测记录，撰写过程中未重测。该说明同时印在第 27 页页脚。

---

## 1. 目录结构

```
report-2026-12/
  index.html          交付物：内联 CSS / JS 的单文件报告（构建产物，勿手改）
  slides.html         拼接后的正文（构建产物，供 diff 与检索）
  pages.json          页码索引：i / id / title / section（构建时从正文反推，不会过期）
  meta.json           标题、副标题、口径声明等元信息（唯一需要手改的元数据）
  build.py            构建：拼正文 → 生成索引 → 内联为 index.html
  src/
    style.css         设计体系（色彩 / 栅格 / 组件 / 动效 / 降级与打印层）
    app.js            运行时（翻页、缩放、计数动画、总览、量测契约）
    parts/a.html      s00–s06  封面 · 摘要 · 定位 · 约束 · 设计 · 结构 · 缺口
    parts/b.html      s07–s13  图捕获 · 归约解剖与内核 · 竞态 · 标定 · MXFP4
    parts/c.html      s14–s19  FP8 · 崩溃归因 · 双算力域 · 放置 · 分层 · 投机
    parts/d.html      s20–s26  三案例 · 正确性 · 口径 · 局限 · 结论
  tools/
    layout_check.js     版式量测运行器（驱动无头 Chromium）
    check-snippet.js    注入页面的几何自检片段
    print.sh            生成 build/report.pdf
  build/              可再生产物：report.pdf / shots/pNN.png / sheet*.png / layout-probe.html
```

## 2. 常用命令

```bash
python3 build.py                 # 改完 src/ 之后必须重新构建
node tools/layout_check.js       # 逐页几何校验（退出码非 0 即有越界）
node tools/layout_check.js --json
bash tools/print.sh              # 生成 27 页 PDF（约 2.4 MiB，矢量文字可检索）
```

`layout_check.js` 需要无头 Chromium：自动在 `/root/.cache/ms-playwright/chromium*` 下查找，
或用 `CHROME_BIN=/path/to/chrome node tools/layout_check.js` 指定。
它把 `index.html` 复制成 `build/layout-probe.html` 并以 `?static=1` 渲染，
因此测的是**动画结束后的最终版式**，与翻页时看到的中间态无关。

## 3. 阅读方式

| 操作 | 说明 |
|---|---|
| `← →` `Space` `PageUp/Dn` `Home/End` | 翻页 |
| 点击画面左 / 右 28% | 上一页 / 下一页；触屏左右滑动同效 |
| `F` / `O` / `R` / `Esc` | 全屏 / 总览目录 / 重放本页动画 / 关闭浮层 |
| `#p7` | 直接跳到第 8 页（页码从 0 计） |
| `?static=1` | 静态流：全部页面纵向铺开、动画落定、隐藏控件；打印与 PDF 用这一层 |

系统开启"减少动态效果"（`prefers-reduced-motion: reduce`）时，所有入场与循环动画自动落定为终态，
信息量不变。

## 4. 版式契约

- 逻辑画布恒为 **1600 × 900**，用 `transform: scale(min(vw/1600, vh/900))` 适配窗口；
  所有尺寸按这一坐标系书写，不做响应式重排。
- 安全框：上下内边距 `78 / 62`，左右 `96`；页脚细线在 **y = 848**，任何内容元素的底边不得越过它。
- 入场动画统一 `.anim` + `style="--d:<ms>"`（延迟）+ `rise`；循环动效挂在裸 class（`grow-x` / `run` /
  `dashdraw` / `breathe` 等），不依赖 JS。
- 每个数字所在页必须有 `.src` 脚注，标注 `文件:行` 或 `README.md §` 与证据级。

## 5. 口径与证据（与正文第 24 页一致）

- **不做横向比较**：报告不与任何其他实现（含同工作区的其他引擎）对比快慢；
  所有百分比的分母是本项目同一软件栈、同一口径下的前一状态。
- **三条不可换算的吞吐口径**：定长载荷（协议 §2/§6）、纯解码边际法（扣除预填充）、服务日志窗口中位值。
  页脚注会写明该页用的是哪一条。
- **证据分级**：实测 / 源码 / 反汇编 / 厂商标称 / 推断；"推断"不得单独成为结论，
  标称值必须与达成率同现；自研低效实现不得用作硬件能力证据。

## 6. 维护守则（踩过的坑，勿重复）

1. **SVG `<text>` 内禁止使用 `<span>`**：须用 `<tspan class="mono">`，否则整块图示退化为流式文本。
2. **`marker-end` 引用的 `<defs>` 必须与被使用的 `<svg>` 同文件**：跨页引用因源页 `visibility:hidden`
   而不绘制（只剩虚线，箭头消失）。
3. **计数元素须在 HTML 里预置终值**：`data-count` 只是动画目标；无脚本、打印、
   或 `requestAnimationFrame` 未触发时，页面必须仍然显示真实数字（含千分位）。
4. **CSS 只做行级修改**：不得用「按 `;` 切分规则体再拼接」的脚本重写 `style.css`——历史版本
   曾因此丢掉全部分号（`.slide{position:absolute↵inset:0}`）导致整表解析中断，而页面仍渲染得
   看似正常。成规模改完 CSS 后，除 `layout_check.js` 外还要核对
   `document.styleSheets[0].cssRules.length`（当前 305 条）：规则数骤降即为解析被截断。
   内联 `style="a:1;a:2"` 的重复声明同样要清，但只改内联属性，不动样式表结构。
5. **新增页只做三件事**：在某个 `parts/*.html` 追加 `<section class="slide" id="sNN"
   data-title="…" data-section="…">`、`python3 build.py`、`node tools/layout_check.js`。
   不要手改 `index.html` / `pages.json`。
6. **打印层只允许一处降级**：隐藏 HUD。胶片颗粒层（`#stage::after` 的 `feTurbulence` 位图）已
   从全稿移除——它的 data-URI MIME 写错，本就没有可见效果，却会让 PDF 从 2.4 MiB 涨到 26 MiB。
   除此之外打印层与屏幕表现完全一致。
7. 图片产物一律留在 `build/`，不得写入 `/tmp`。

## 7. 页面索引

| # | id | 章节 | 标题 |
|--:|---|---|---|
| 00 | s0 | COVER | 封面 |
| 01 | s1 | ABSTRACT | 摘要 |
| 02 | s2 | POSITION | 谱系与定位 |
| 03 | s3 | CONSTRAINTS | 四类约束 |
| 04 | s4 | DESIGN | 五项设计 |
| 05 | s5 | ARCHITECTURE | 系统结构 |
| 06 | s6 | GAP ANALYSIS | 生态缺口清单 |
| 07 | s7 | DESIGN 01 | 零分配图捕获 |
| 08 | s8 | ANATOMY | 归约延迟解剖 |
| 09 | s9 | DESIGN 02 | 单发归约内核 |
| 10 | s10 | CORRECTNESS | 对齐竞态与修复 |
| 11 | s11 | CALIBRATION | 能力标定 |
| 12 | s12 | DESIGN 03 | MXFP4 通路 |
| 13 | s13 | DESIGN 03 / DEFECTS | 槽位翻倍与静默缺陷 |
| 14 | s14 | DESIGN 04 | FP8 通路完善 |
| 15 | s15 | ROOT CAUSE | 静默崩溃归因 |
| 16 | s16 | DESIGN 05 | 双算力域并行 |
| 17 | s17 | DESIGN 05 / PLACEMENT | 热专家与主机内核 |
| 18 | s18 | MEMORY HIERARCHY | 分层与装载 |
| 19 | s19 | SCHEDULING | 自适应投机解码 |
| 20 | s20 | CASE 01 | 案例一 · 全驻留 |
| 21 | s21 | CASE 02 | 案例二 · 单卡分层 |
| 22 | s22 | CASE 03 | 案例三 · 跨平台 |
| 23 | s23 | VALIDATION | 正确性工程 |
| 24 | s24 | METHODOLOGY | 口径与纪律 |
| 25 | s25 | LIMITATIONS | 局限 |
| 26 | s26 | CONCLUSION | 结论 |
