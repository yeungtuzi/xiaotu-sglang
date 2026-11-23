import re
p = "dev-docs/slides/xiaotu_sglang_musa_2026-11-24.html"
s = open(p, encoding="utf-8").read()

start = s.index("<!-- 5.2 全量扫描 -->")
end = s.index("</section>", s.index('<!-- 5.2 全量扫描 -->')) + len("</section>")

new = """<!-- 5.2 全量扫描 -->
<section class="slide">
  <h2><span class="n">07</span>5.2 干净栈全量扫描：prefill 3,732 / 并发 696 tok/s</h2>
  <svg viewBox="0 0 1080 330" width="100%" height="300" style="margin-top:-6px">
    <!-- y 轴 0..700 -->
    <g font-size="13" fill="#9aa7b4">
      <line x1="74" y1="24" x2="74" y2="280" stroke="#26303b"/>
      <line x1="74" y1="280" x2="1030" y2="280" stroke="#26303b"/>
      <line x1="74" y1="208.6" x2="1025" y2="208.6" stroke="#1e2732"/>
      <line x1="74" y1="137.1" x2="1025" y2="137.1" stroke="#1e2732"/>
      <line x1="74" y1="65.7" x2="1025" y2="65.7" stroke="#1e2732"/>
      <text x="66" y="284" text-anchor="end">0</text>
      <text x="66" y="212" text-anchor="end">200</text>
      <text x="66" y="141" text-anchor="end">400</text>
      <text x="66" y="70" text-anchor="end">600</text>
      <text x="74" y="300" text-anchor="middle">1</text>
      <text x="184" y="300" text-anchor="middle">4</text>
      <text x="294" y="300" text-anchor="middle">8</text>
      <text x="404" y="300" text-anchor="middle">16</text>
      <text x="514" y="300" text-anchor="middle">32</text>
      <text x="624" y="300" text-anchor="middle">64</text>
      <text x="734" y="300" text-anchor="middle">128</text>
      <text x="844" y="300" text-anchor="middle">192</text>
      <text x="954" y="300" text-anchor="middle">256</text>
      <text x="550" y="326" text-anchor="middle" font-size="14">并发请求数 bs</text>
      <text x="20" y="152" font-size="14" transform="rotate(-90 20 152)" text-anchor="middle">纯 decode 聚合 tok/s</text>
    </g>
    <!-- 4.3.5 基线（蓝） -->
    <polyline fill="none" stroke="#4ea1ff" stroke-width="3"
      points="74,273.2 294,251.8 514,207.5 624,166.8 734,97.5 844,47.5 954,88.9"/>
    <g fill="#4ea1ff">
      <circle cx="74" cy="273.2" r="4.5"/><circle cx="294" cy="251.8" r="4.5"/><circle cx="514" cy="207.5" r="4.5"/>
      <circle cx="624" cy="166.8" r="4.5"/><circle cx="734" cy="97.5" r="4.5"/><circle cx="844" cy="47.5" r="5.5"/>
      <circle cx="954" cy="88.9" r="4.5"/>
    </g>
    <!-- 5.2 干净栈（绿） -->
    <polyline fill="none" stroke="#3ddc97" stroke-width="3"
      points="74,273.4 184,263.0 294,256.4 404,216.4 514,205.1 624,159.6 734,77.2 844,31.6 954,73.3"/>
    <g fill="#3ddc97">
      <circle cx="74" cy="273.4" r="4.5"/><circle cx="184" cy="263.0" r="4.5"/><circle cx="294" cy="256.4" r="4.5"/>
      <circle cx="404" cy="216.4" r="4.5"/><circle cx="514" cy="205.1" r="4.5"/><circle cx="624" cy="159.6" r="4.5"/>
      <circle cx="734" cy="77.2" r="4.5"/><circle cx="844" cy="31.6" r="5.5"/><circle cx="954" cy="73.3" r="4.5"/>
    </g>
    <text x="838" y="40" fill="#4ea1ff" font-size="14" text-anchor="end">651 旧峰值</text>
    <text x="852" y="24" fill="#3ddc97" font-size="14">696 新峰值</text>
    <text x="930" y="64" fill="#3ddc97" font-size="13">578.7</text>
    <text x="946" y="40" fill="#4ea1ff" font-size="13">535</text>
    <text x="700" y="92" fill="#3ddc97" font-size="13">568</text>
    <text x="700" y="118" fill="#4ea1ff" font-size="13">512</text>
  </svg>
  <p class="sub" style="margin:0 0 4px">
    <span style="color:#4ea1ff">■</span> MUSA 4.3.5 + MCCL 2.1.5（基线）&nbsp;&nbsp;
    <span style="color:#3ddc97">■</span> MUSA 5.2.0 + MCCL 2.4.0（干净栈）&nbsp;&nbsp;
    <span style="opacity:.75;font-size:14px">两条线均为"纯 decode 边际法"，大并发段可直接比较（bs=128/192/256 分别 +11% / +6.8% / +8%）；bs≤8 段旧数据取自 new=256 口径，仅供参考</span>
  </p>
  <div class="grid g2" style="margin-top:2px">
    <div>
      <table>
        <tr><th>prefill</th><th class="num">非 MTP</th><th class="num">MTP</th></tr>
        <tr><td>1K</td><td class="num good">2,145</td><td class="num">1,842</td></tr>
        <tr><td>4K</td><td class="num good">3,328</td><td class="num">3,041</td></tr>
        <tr><td>16K</td><td class="num good">3,732</td><td class="num">3,448</td></tr>
      </table>
    </div>
    <div>
      <table>
        <tr><th>decode（MTP 对比）</th><th class="num">bs=1</th><th class="num">bs=8</th><th class="num">bs=64</th><th class="num">bs=192</th></tr>
        <tr><td>非 MTP</td><td class="num">18.5</td><td class="num">66.2</td><td class="num">337.2</td><td class="num good">695.6</td></tr>
        <tr><td>MTP</td><td class="num good">31.0</td><td class="num good">102.8</td><td class="num">225.7</td><td class="num">289.9</td></tr>
      </table>
    </div>
  </div>
  <div class="foot"><span>5.2 全量扫描</span><span class="c"></span></div>
</section>"""

s = s[:start] + new + s[end:]
open(p, "w", encoding="utf-8").write(s)
print("slide 07 replaced; sections:", s.count("<section"), s.count("</section>"))
