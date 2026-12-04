/* ============================================================
   xiaotu-sglang · report runtime
   工程契约与 vllm-xtu-moe deck 同源：
     唯一状态源 slides[k].classList('active')；
     入场动画 = .anim + --d(ms)，循环动画挂在裸 class；
     导出 window.__deck 供版式量测脚本使用。
   相对 deck-2026-10 的四点修正：
     1) 页内动画全部由 CSS class + --d 承担，不保留页 id 硬编码的 JS ticker；
     2) 播放头一类量测若需引入，用 offsetLeft/offsetWidth（局部坐标），避免 transform:scale 下二次缩放；
     3) 不保留未使用的 keyframes / 组件死代码；
     4) .thin 有定义。
   ============================================================ */
(function () {
  'use strict';

  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const reduced = () => window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

  const STATIC = /[?&]static=1\b/.test(location.search);   // 打印 / 归档模式
  const stage = $('#stage');
  const slides = $$('.slide');
  const total = slides.length;
  let cur = 0;

  /* ---------- 等比缩放：1600×900 逻辑画布 ---------- */
  function fit() {
    if (STATIC) { stage.style.setProperty('--s', 1); return; }
    const s = Math.min(innerWidth / 1600, innerHeight / 900);
    stage.style.setProperty('--s', s);
  }
  addEventListener('resize', fit);
  fit();

  /* ---------- 数字滚动 ---------- */
  function animateCounters(slide) {
    if (!slide) return;
    $$('[data-count]', slide).forEach(el => {
      const target = parseFloat(el.dataset.count);
      if (!Number.isFinite(target)) return;
      const dec = parseInt(el.dataset.decimals || '0', 10);
      const pre = el.dataset.prefix || '', suf = el.dataset.suffix || '';
      const put = v => {
        const t = Math.abs(v) >= 1000
          ? v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec })
          : v.toFixed(dec);
        el.textContent = pre + t + suf;
      };
      if (reduced() || STATIC) { put(target); return; }
      const t0 = performance.now(), dur = 900;
      put(0);
      const step = now => {
        const p = Math.min(1, (now - t0) / dur);
        put(target * (1 - Math.pow(1 - p, 3)));
        if (p < 1) requestAnimationFrame(step); else put(target);
      };
      requestAnimationFrame(step);
    });
  }

  /* ---------- 装配 ---------- */
  const overview = $('#overview');
  let ovBuilt = false;

  function show(i, opts) {
    i = Math.max(0, Math.min(total - 1, i));
    if (i === cur && !(opts && opts.force)) return;
    slides.forEach((s, k) => s.classList.toggle('active', k === i));
    cur = i;
    const s = slides[i];
    $('#progress').style.width = ((i + 1) / total * 100) + '%';
    $('#counter').textContent = String(i + 1).padStart(2, '0') + ' / ' + total;
    $('#crumb').textContent = s.dataset.title || '';
    history.replaceState(null, '', '#p' + i);
    if (!reduced()) animateCounters(s);
    if (opts && opts.focus) s.focus();
  }
  const next = () => show(cur + 1);
  const prev = () => show(cur - 1);
  function replay() {
    const s = slides[cur];
    s.classList.remove('active');
    void s.offsetWidth;              // 强制 reflow 以重启动画
    s.classList.add('active');
    animateCounters(s);
  }
  function toggleFull() {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen && document.documentElement.requestFullscreen();
    else document.exitFullscreen && document.exitFullscreen();
  }
  function toggleOverview() {
    if (!overview) return;
    if (!ovBuilt) {
      const list = $('#ovList');
      slides.forEach((s, i) => {
        const d = document.createElement('div');
        d.className = 'it';
        d.innerHTML = '<span class="n">' + String(i + 1).padStart(2, '0') +
                      '</span><span class="t">' + (s.dataset.title || '') +
                      '</span><span class="sec">' + (s.dataset.section || '') + '</span>';
        d.addEventListener('click', () => { show(i); overview.classList.remove('open'); });
        list.appendChild(d);
      });
      ovBuilt = true;
    }
    overview.classList.toggle('open');
  }

  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case 'ArrowRight': case 'PageDown': case ' ': e.preventDefault(); next(); break;
      case 'ArrowLeft': case 'PageUp': e.preventDefault(); prev(); break;
      case 'Home': e.preventDefault(); show(0); break;
      case 'End': e.preventDefault(); show(total - 1); break;
      case 'f': case 'F': e.preventDefault(); toggleFull(); break;
      case 'o': case 'O': e.preventDefault(); toggleOverview(); break;
      case 'r': case 'R': e.preventDefault(); replay(); break;
      case 'Escape': overview && overview.classList.remove('open'); break;
    }
  });

  /* 指针 / 触摸：左 28% 后退 */
  stage.addEventListener('click', e => {
    if (e.target.closest('a,button,input')) return;
    const r = stage.getBoundingClientRect();
    (e.clientX - r.left) / r.width < 0.28 ? prev() : next();
  });
  let tx = 0, ty = 0;
  stage.addEventListener('touchstart', e => { const t = e.changedTouches[0]; tx = t.clientX; ty = t.clientY; }, { passive: true });
  stage.addEventListener('touchend', e => {
    const t = e.changedTouches[0], dx = t.clientX - tx, dy = t.clientY - ty;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) (dx < 0 ? next : prev)();
  }, { passive: true });

  function boot() {
    if (STATIC) {
      document.body.classList.add('static');
      slides.forEach(s => s.classList.add('active'));
      animateCounters(document);
      return;
    }
    const h = parseInt((location.hash || '').replace('#p', ''), 10);
    show(Number.isFinite(h) ? h : 0, { force: true });
  }

  window.__deck = {
    show, next, prev, replay, toggleFull, toggleOverview, total
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
