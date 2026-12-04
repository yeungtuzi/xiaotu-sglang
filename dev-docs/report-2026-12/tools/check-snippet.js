/* 版式自检：在 ?static=1 下逐页测量，结果写入 <pre id="lreport">。
   判据与 vllm-xtu-moe deck 的 LAYOUT_CHECK.md 同源，并加一条底线：
   任何内容元素的底边不得越过 848px（页脚细线所在的基线）。 */
(function () {
  var FRAME = { l: 96, r: 96, t: 78, b: 44 };
  var BASELINE = 848, H = 900, W = 1600;
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var report = [];

  slides.forEach(function (s, i) {
    var sb = s.getBoundingClientRect();
    var maxBottom = 0, minTop = 1e9, issues = [];
    var els = Array.prototype.slice.call(s.querySelectorAll('*'));
    els.forEach(function (el) {
      if (el.id === 'lreport') return;
      if (el.closest('.cv-bg, .orbits')) return;     // 封面装饰层，允许出血
      var rb = el.getBoundingClientRect();
      if (rb.height >= 860 && rb.width >= 1400) return;   // 满幅容器：由子元素承担判据
      if (el.classList.contains('src')) return;      // 来源行固定于 848
      var r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) return;
      var top = r.top - sb.top, bot = r.bottom - sb.top;
      var left = r.left - sb.left, right = r.right - sb.left;
      if (bot > maxBottom) maxBottom = bot;
      if (top < minTop) minTop = top;
      var tag = (el.tagName.toLowerCase()) + (el.id ? '#' + el.id : '') +
                (el.className && typeof el.className === 'string' ? '.' + el.className.trim().split(/\s+/)[0] : '');
      if (bot > H - FRAME.b) issues.push({ t: 'overflow-bottom', e: tag, px: +(bot - (H - FRAME.b)).toFixed(1) });
      else if (bot > BASELINE + 1) issues.push({ t: 'below-baseline', e: tag, px: +(bot - BASELINE).toFixed(1) });
      if (right > W - FRAME.r + 1) issues.push({ t: 'overflow-right', e: tag, px: +(right - (W - FRAME.r)).toFixed(1) });
      if (left < FRAME.l - 1) issues.push({ t: 'left-of-frame', e: tag, px: +(FRAME.l - left).toFixed(1) });
      if (top < FRAME.t - 1) issues.push({ t: 'above-frame', e: tag, px: +(FRAME.t - top).toFixed(1) });
    });
    report.push({
      i: i, id: s.id, title: s.getAttribute('data-title') || '',
      bottom: +maxBottom.toFixed(1), top: +(minTop === 1e9 ? 0 : minTop).toFixed(1),
      issues: issues
    });
  });

  var pre = document.createElement('pre');
  pre.id = 'lreport';
  pre.style.display = 'none';
  pre.textContent = '@@LAYOUT-BEGIN@@' + JSON.stringify({ v: 1, w: innerWidth, h: innerHeight, pages: report }) + '@@LAYOUT-END@@';
  document.body ? document.body.appendChild(pre) : document.documentElement.appendChild(pre);
})();
