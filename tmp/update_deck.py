import re, io, sys

p = "dev-docs/slides/xiaotu_sglang_musa_2026-11-24.html"
s = open(p, encoding="utf-8").read()

# ---------- 1) 封面数字 ----------
s = s.replace(
    '<p class="sub">案例：<b>Qwen3.8-Flash-Next-MXFP4</b>（2×MTT S5000，TP=2）——用于跑通与调优的载体<br>从 12.5 → 17.9 tok/s（+43%）· 单流 MTP 23–28 tok/s · 192 路并发 650 tok/s（36×）· prefill 4133 tok/s</p>',
    '<p class="sub">案例：<b>Qwen3.8-Flash-Next-MXFP4</b>（2×MTT S5000，TP=2）——用于跑通与调优的载体<br>'
    '2026-11-24 升级到 <b>MUSA 5.2.0 + MCCL 2.4.0</b>（干净镜像）：单流 18.5 / MTP <b>31.0</b> tok/s · '
    '192 路并发 <b>696</b> tok/s · prefill <b>3,732</b> tok/s · AR 延迟 −41%</p>'
)
s = s.replace(
    '<div class="card"><div class="lab">单流 decode</div><div class="big good">17.9<span class="u">tok/s</span></div><div class="note">物理上限 26–27</div></div>',
    '<div class="card"><div class="lab">单流 decode</div><div class="big good">18.5<span class="u">tok/s</span></div><div class="note">MTP 开则 31.0（+68%）</div></div>'
)
s = s.replace(
    '<div class="card"><div class="lab">单流 MTP</div><div class="big good">23–28<span class="u">tok/s</span></div><div class="note">4K / 8K 上下文</div></div>',
    '<div class="card"><div class="lab">单流 MTP</div><div class="big good">31.0<span class="u">tok/s</span></div><div class="note">旧栈 23.4 → +33%</div></div>'
)
s = s.replace(
    '<div class="card"><div class="lab">并发 192</div><div class="big acc">650<span class="u">tok/s</span></div><div class="note">纯 decode，单流 36×</div></div>',
    '<div class="card"><div class="lab">并发 192</div><div class="big acc">696<span class="u">tok/s</span></div><div class="note">纯 decode，旧栈 651</div></div>'
)
s = s.replace(
    '<div class="card"><div class="lab">prefill</div><div class="big acc">4133<span class="u">tok/s</span></div><div class="note">≈ 3× 双 A100</div></div>',
    '<div class="card"><div class="lab">prefill 16K</div><div class="big acc">3,732<span class="u">tok/s</span></div><div class="note">chunk=32768，无需压到 8K</div></div>'
)

# ---------- 2) 结论速览表 ----------
old_tbl = """    <tr><th>指标</th><th class="num">攻关前</th><th class="num">最终</th><th class="num">提升</th><th>参照</th></tr>
    <tr><td>单流 decode（基础）</td><td class="num">12.5</td><td class="num good">17.9 tok/s</td><td class="num">+43%</td><td>物理上限 26–27</td></tr>
    <tr><td>单流 MTP（投机 5 token/步）</td><td class="num">—</td><td class="num good">23.4 / 28.0</td><td class="num">—</td><td>4K / 8K</td></tr>
    <tr><td>纯 decode 并发 192（峰值）</td><td class="num">—</td><td class="num good">650 tok/s</td><td class="num">36× 单流</td><td>图内上限 1021</td></tr>
    <tr><td>prefill（10.9K prompt）</td><td class="num">1,732</td><td class="num good">4,133 tok/s</td><td class="num">+139%</td><td>≈ 3× 双 A100</td></tr>
    <tr><td>MTP 并发 8</td><td class="num">—</td><td class="num good">79.4 tok/s</td><td class="num">—</td><td>图容量须 = bs×draft</td></tr>"""
new_tbl = """    <tr><th>指标</th><th class="num">攻关前</th><th class="num">4.3.5 基线</th><th class="num">MUSA 5.2 升级后</th><th>说明</th></tr>
    <tr><td>单流 decode（基础）</td><td class="num">12.5</td><td class="num">17.9</td><td class="num good">18.5 tok/s</td><td>MTP 开则 <b>31.0</b></td></tr>
    <tr><td>MTP 单流</td><td class="num">—</td><td class="num">23.4 / 28.0</td><td class="num good">31.0 tok/s</td><td>+33%（4K 口径）</td></tr>
    <tr><td>纯 decode 并发 192（峰值）</td><td class="num">—</td><td class="num">651</td><td class="num good">696 tok/s</td><td>+6.8%；128 路 +11%</td></tr>
    <tr><td>prefill（16K prompt）</td><td class="num">1,732</td><td class="num">4,005（8K）</td><td class="num good">3,732 tok/s</td><td>chunk=32768</td></tr>
    <tr><td>MCCL 5 KB all-reduce</td><td class="num">—</td><td class="num">42.0 µs</td><td class="num good">24.9 µs</td><td>固定延迟 −41%</td></tr>"""
assert old_tbl in s
s = s.replace(old_tbl, new_tbl)

s = s.replace(
    '<p>功能与正确性已打通（MXFP4 + Qwen3.8-Next-Flash 移植），<span class="hl">prefill 达到 3× 双 A100、decode 单流 23–28 tok/s 且随并发持续增长至 192 路 650 tok/s</span>；剩余瓶颈是<span class="hl">MCCL all-reduce 的高延迟</span>与<span class="hl">软件对硬件的利用率</span>。</p>',
    '<p>功能与正确性已打通（MXFP4 + Qwen3.8-Next-Flash 移植），并<b>整体升级到 MUSA 5.2.0 + MCCL 2.4.0 的干净镜像</b>：'
    '<span class="hl">AR 固定延迟 42.0 → 24.9 µs（−41%）、单流 MTP 31.0 tok/s、并发 192 路 696 tok/s、prefill 16K 3,732 tok/s</span>。'
    '剩余瓶颈是<span class="hl">MTLink 未被使用（带宽仍 31 GB/s）</span>与<span class="hl">软件对硬件的利用率</span>。</p>'
)

# ---------- 3) decode 页补一句"这是 4.3.5 基线" ----------
s = s.replace(
    '<div class="foot"><span>decode 扩展性</span>',
    '<div class="foot"><span>decode 扩展性（4.3.5 + MCCL 2.1.5 基线）</span>'
)

# ---------- 4) 新增两页：5.2 升级 + 全量扫描 ----------
slide_upgrade = """
<!-- 5.2 升级 -->
<section class="slide">
  <h2><span class="n">06</span>升级到 MUSA 5.2.0 + MCCL 2.4.0：AR 延迟 −41%</h2>
  <p class="sub" style="margin:-12px 0 8px">MCCL 的 <b>5 KB all-reduce 固定延迟</b>是单流 decode 的主要瓶颈（147 次/步）。用模型 <code>t = a + bytes/B</code> 对四个栈做两点拟合：</p>
  <table>
    <tr><th>栈</th><th class="num">5 KB AR</th><th class="num">固定延迟 a</th><th class="num">渐近带宽 B</th></tr>
    <tr><td>MUSA 4.3.5 + MCCL 2.1.5（旧）</td><td class="num">42.0 µs</td><td class="num">41.8 µs</td><td class="num">31.0 GB/s</td></tr>
    <tr><td>MUSA 4.3.10 + MCCL 2.1.10（厂商 training-suite）</td><td class="num">40.2 µs</td><td class="num">40.0 µs</td><td class="num">30.9 GB/s</td></tr>
    <tr><td>MUSA 5.1.0 + MCCL 2.3.0</td><td class="num good">24.4 µs</td><td class="num good">24.2 µs</td><td class="num">31.1 GB/s</td></tr>
    <tr><td><b>MUSA 5.2.0 + MCCL 2.4.0</b></td><td class="num good">24.9 µs</td><td class="num good">24.7 µs</td><td class="num">31.0 GB/s</td></tr>
  </table>
  <div class="grid g3" style="margin-top:12px">
    <div class="card"><div class="lab">固定延迟</div><div class="big good">−41%</div><div class="note">41.8 → 24.7 µs</div></div>
    <div class="card"><div class="lab">渐近带宽</div><div class="big">不变</div><div class="note">四代都是 31 GB/s</div></div>
    <div class="card"><div class="lab">5 KB 中搬运占比</div><div class="big acc">0.39%</div><div class="note">纯延迟问题</div></div>
  </div>
  <ul style="margin-top:8px">
    <li><b>干净镜像</b> <code>xiaotu/sglang-musa52:v1</code>：厂商 torch 2.11.0.post2+musa5.2.0 与 torch_musa 2.11、MCCL 2.4.0、muDNN 3.4.0、Triton-MUSA 3.6.0、<b>sglang-kernel 0.4.2.post2（源码编译）</b>、TileLang 0.1.8 —— <b>零 4.3.5 遗留</b>；</li>
    <li><b>顺手修掉"假天花板"</b>：旧栈混用 4.3.5 编的厂家 .so 导致 <b>bs≥3 必崩</b>（崩法每次不同，ABI 内存破坏）；全 5.2 原生后同一负载直接通过，也推翻了"16K 必须 chunk=8192"的旧结论；</li>
    <li>16 MB 大消息仍 563 µs（31 GB/s）——若走 MTLink（240 GB/s）应约 70 µs，<b>8 倍差距全在"MTLink 未被使用"</b>。</li>
  </ul>
  <div class="foot"><span>MUSA 5.2 升级</span><span class="c"></span></div>
</section>

<!-- 5.2 全量扫描 -->
<section class="slide">
  <h2><span class="n">07</span>5.2 干净栈全量扫描：prefill 3,732 / 并发 696 tok/s</h2>
  <div class="grid g2">
    <div>
      <h3 style="margin-top:0">prefill（tok/s）</h3>
      <table>
        <tr><th>载荷</th><th class="num">非 MTP</th><th class="num">MTP</th></tr>
        <tr><td>1K</td><td class="num good">2,145</td><td class="num">1,842</td></tr>
        <tr><td>4K</td><td class="num good">3,328</td><td class="num">3,041</td></tr>
        <tr><td>16K</td><td class="num good">3,732</td><td class="num">3,448</td></tr>
      </table>
      <p class="sub" style="font-size:14px;margin-top:6px">全程 <code>--chunked-prefill-size 32768</code>；旧的"必须 8192"是 ABI 事故。</p>
    </div>
    <div>
      <h3 style="margin-top:0">解码（纯 decode tok/s，边际法）</h3>
      <table>
        <tr><th class="num">bs</th><th class="num">非 MTP</th><th class="num">MTP</th></tr>
        <tr><td class="num">1</td><td class="num">18.5</td><td class="num good">31.0</td></tr>
        <tr><td class="num">4</td><td class="num good">47.6</td><td class="num">29.9</td></tr>
        <tr><td class="num">8</td><td class="num">66.2</td><td class="num good">102.8</td></tr>
        <tr><td class="num">16</td><td class="num good">178.0</td><td class="num">109.4</td></tr>
        <tr><td class="num">32</td><td class="num good">209.8</td><td class="num">180.3</td></tr>
        <tr><td class="num">64</td><td class="num good">337.2</td><td class="num">225.7</td></tr>
        <tr><td class="num">128</td><td class="num good">567.8</td><td class="num">238.3</td></tr>
        <tr><td class="num"><b>192</b></td><td class="num good"><b>695.6</b></td><td class="num">289.9</td></tr>
        <tr><td class="num">256</td><td class="num good">578.7</td><td class="num">257.8</td></tr>
      </table>
    </div>
  </div>
  <ul style="margin-top:4px">
    <li><b>MTP 只在 bs=1/8 有正收益</b>（单流 +68%，历史最好 31.0 tok/s），bs≥16 后被 draft 开销压过 ⇒ <b>大并发必须关 MTP</b>；</li>
    <li>非 MTP 峰值 <b>bs=192 = 695.6 tok/s</b>（旧栈 651.6，<b>+6.8%</b>）；bs=128/256 分别 <b>+11% / +8%</b>，与 AR 延迟 −41% 的方向一致。</li>
  </ul>
  <div class="foot"><span>5.2 全量扫描</span><span class="c"></span></div>
</section>
"""

anchor = "<!-- 6 强调4：解读 -->"
assert anchor in s
s = s.replace(anchor, slide_upgrade + "\n" + anchor, 1)

# ---------- 5) 新增"遗留问题"页（放在建议之前） ----------
slide_todo = """
<!-- 遗留问题 -->
<section class="slide">
  <h2><span class="n">14</span>遗留问题（截至 2026-11-24，共 8 项）</h2>
  <table>
    <tr><th>#</th><th>问题</th><th>现状 / 影响</th><th>建议</th></tr>
    <tr><td class="num">1</td><td><b>厂商 pip 源 403</b>（dl.mthreads.com …/simple）</td><td>拿不到 5.2 官方 sglang-kernel / MATE / TileLang wheel</td><td>厂商网络或账号；否则沿用"源码编译 + 可选依赖"</td></tr>
    <tr><td class="num">2</td><td>mate / compressed_tensors / FA3 / deep_gemm 缺失</td><td>已改为"缺失即跳过"（带 .bak 补丁）</td><td>走多模态 / DeepGEMM 前补齐 5.2 wheel</td></tr>
    <tr><td class="num">3</td><td><b>MTLink 未承载数据</b></td><td>16 MB AR 563 µs（31 GB/s），理论 ~70 µs</td><td>需厂商确认 MT2 链路</td></tr>
    <tr><td class="num">4</td><td>kernel 内 AR 未验证</td><td>5.2 头文件已有 register / window / LSA pointer</td><td>做 LSA 直写 + ACE reduce，目标再降一个量级</td></tr>
    <tr><td class="num">5</td><td>MTP 大并发退化</td><td>bs≥16 比非 MTP 慢 14%–33%</td><td>按并发自适应开关（bs≤8 开）</td></tr>
    <tr><td class="num">6</td><td>并发回落</td><td>bs=256（578.7）&lt; bs=192（695.6）</td><td>查 KV 分页 / 图 bucket / 调度拥塞</td></tr>
    <tr><td class="num">7</td><td>依赖版本敏感</td><td>transformers 必须 5.6.0、numpy 必须 1.26.4</td><td>固化进镜像，勿随手升级</td></tr>
    <tr><td class="num">8</td><td>运行态</td><td>容器 sgl52run 当前为 MTP-draft2（GPU1/2，31004）</td><td>恢复生产切非 MTP 脚本</td></tr>
  </table>
  <div class="foot"><span>遗留问题</span><span class="c"></span></div>
</section>
"""
anchor2 = "<!-- 12 建议 -->"
assert anchor2 in s
s = s.replace(anchor2, slide_todo + "\n" + anchor2, 1)

# ---------- 6) 附录补上 5.2 复现 ----------
s = s.replace(
    '<h3>MTP（图容量必须 = 并发 × draft）</h3>',
    '<h3>MUSA 5.2.0 + MCCL 2.4.0（干净镜像）</h3>\n'
    '  <p style="font-size:15px;line-height:1.5"><code>docker start sgl52run   # 镜像 xiaotu/sglang-musa52:v1\n'
    'docker exec sgl52run bash -c "LOG=/h/probe/x.log bash /h/run52.sh"      # 非 MTP\n'
    'docker exec sgl52run bash -c "LOG=/h/probe/x.log bash /h/run52_mtp.sh"  # MTP draft=4</code></p>\n'
    '  <h3>MTP（图容量必须 = 并发 × draft）</h3>'
)

# ---------- 7) 重新编号（按文档顺序） ----------
cnt = [0]
def repl(m):
    cnt[0] += 1
    return '<span class="n">%02d</span>' % cnt[0]
s = re.sub(r'<span class="n">\d+</span>', repl, s)

open(p, "w", encoding="utf-8").write(s)
print("slides numbered:", cnt[0], "sections:", s.count('<section class="slide'))
