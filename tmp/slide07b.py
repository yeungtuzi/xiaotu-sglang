p = "dev-docs/slides/xiaotu_sglang_musa_2026-11-24.html"
s = open(p, encoding="utf-8").read()
start = s.index("<!-- 5.2 全量扫描 -->")
end = s.index("</section>", start) + len("</section>")

new = """<!-- 5.2 全量扫描 -->
<section class="slide">
  <h2><span class="n">07</span>5.2 干净栈全量扫描：prefill 3,732 / 并发 696 tok/s</h2>
  <svg viewBox="0 0 1080 330" width="100%" height="290" style="margin-top:-8px">
    <!-- y 轴 0..800 -->
    <g font-size="13" fill="#9aa7b4">
      <line x1="80" y1="24" x2="80" y2="280" stroke="#26303b"/>
      <line x1="80" y1="280" x2="1020" y2="280" stroke="#26303b"/>
      <line x1="80" y1="216" x2="1015" y2="216" stroke="#1e2732"/>
      <line x1="80" y1="152" x2="1015" y2="152" stroke="#1e2732"/>
      <line x1="80" y1="88" x2="1015" y2="88" stroke="#1e2732"/>
      <line x1="80" y1="24" x2="1015" y2="24" stroke="#1e2732"/>
      <text x="72" y="284" text-anchor="end">0</text>
      <text x="72" y="220" text-anchor="end">200</text>
      <text x="72" y="156" text-anchor="end">400</text>
      <text x="72" y="92" text-anchor="end">600</text>
      <text x="72" y="28" text-anchor="end">800</text>
      <text x="120" y="300" text-anchor="middle">32</text>
      <text x="330" y="300" text-anchor="middle">64</text>
      <text x="540" y="300" text-anchor="middle">128</text>
      <text x="750" y="300" text-anchor="middle">192</text>
      <text x="960" y="300" text-anchor="middle">256</text>
      <text x="550" y="326" text-anchor="middle" font-size="14">并发请求数 bs</text>
      <text x="22" y="152" font-size="14" transform="rotate(-90 22 152)" text-anchor="middle">纯 decode 聚合 tok/s</text>
    </g>
    <!-- 4.3.5 基线（蓝） -->
    <polyline fill="none" stroke="#4ea1ff" stroke-width="3"
      points="120,215.0 330,178.6 540,116.2 750,71.5 960,108.7"/>
    <g fill="#4ea1ff">
      <circle cx="120" cy="215.0" r="5"/><circle cx="330" cy="178.6" r="5"/>
      <circle cx="540" cy="116.2" r="5"/><circle cx="750" cy="71.5" r="6"/>
      <circle cx="960" cy="108.7" r="5"/>
    </g>
    <!-- 5.2 干净栈（绿） -->
    <polyline fill="none" stroke="#3ddc97" stroke-width="3"
      points="120,212.9 330,172.1 540,98.3 750,57.4 960,94.8"/>
    <g fill="#3ddc97">
      <circle cx="120" cy="212.9" r="5"/><circle cx="330" cy="172.1" r="5"/>
      <circle cx="540" cy="98.3" r="5"/><circle cx="750" cy="57.4" r="6"/>
      <circle cx="960" cy="94.8" r="5"/>
    </g>
    <text x="560" y="112" fill="#4ea1ff" font-size="14">512</text>
    <text x="560" y="90" fill="#3ddc97" font-size="14">568（+11%）</text>
    <text x="768" y="66" fill="#4ea1ff" font-size="14">651</text>
    <text x="768" y="48" fill="#3ddc97" font-size="14">696（+6.8%）</text>
    <text x="978" y="104" fill="#4ea1ff" font-size="13">535</text>
    <text x="978" y="86" fill="#3ddc97" font-size="13">579（+8%）</text>
    <text x="128" y="205" fill="#4ea1ff" font-size="13">203</text>
    <text x="128" y="230" fill="#3ddc97" font-size="13">210</text>
  </svg>
  <p class="sub" style="margin:0 0 4px">
    <span style="color:#4ea1ff">■</span> MUSA 4.3.5 + MCCL 2.1.5（基线）&nbsp;&nbsp;
    <span style="color:#3ddc97">■</span> MUSA 5.2.0 + MCCL 2.4.0（干净栈）&nbsp;&nbsp;
    <span style="opacity:.75;font-size:14px">同一口径（纯 decode 边际法）；单流段另计：17.89 → 18.5（MTP 23.4 → 31.0）</span>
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
        <tr><th>MTP 何时该开</th><th class="num">bs=1</th><th class="num">bs=8</th><th class="num">bs=64</th><th class="num">bs=192</th></tr>
        <tr><td>非 MTP</td><td class="num">18.5</td><td class="num">66.2</td><td class="num">337.2</td><td class="num good">695.6</td></tr>
        <tr><td>MTP</td><td class="num good">31.0</td><td class="num good">102.8</td><td class="num">225.7</td><td class="num">289.9</td></tr>
      </table>
    </div>
  </div>
  <div class="foot"><span>5.2 全量扫描</span><span class="c"></span></div>
</section>"""

s = s[:start] + new + s[end:]
open(p, "w", encoding="utf-8").write(s)
print("ok sections:", s.count("<section"), s.count("</section>"))
