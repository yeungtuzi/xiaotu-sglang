#!/usr/bin/env node
'use strict';
/* 版式量测运行器
   用法：node tools/layout_check.js [--json] [--browser <可执行文件路径>]
   原理：把 tools/check-snippet.js 注入 index.html 的副本（build/layout-probe.html），
         以 ?static=1 让所有页同时可见，用无头 Chromium --dump-dom 取回几何数据。
   判据：内容元素底边 ≤ 848（页脚细线基线）；不越出 1600×900 与左右 96 / 上 78 的安全框。
   退出码：0 通过 · 1 存在越界或压线 · 2 无法运行 */
const fs = require('fs');
const path = require('path');
const cp = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const BUILD = path.join(ROOT, 'build');
const PROBE = path.join(BUILD, 'layout-probe.html');
const BASE = '/root/.cache/ms-playwright';

function findBrowser(explicit) {
  const cands = [];
  if (explicit) cands.push(explicit);
  if (process.env.CHROME_BIN) cands.push(process.env.CHROME_BIN);
  try {
    for (const d of fs.readdirSync(BASE)) {
      if (!/chromium/.test(d)) continue;
      cands.push(path.join(BASE, d, 'chrome-headless-shell-linux64', 'chrome-headless-shell'));
      cands.push(path.join(BASE, d, 'chrome-linux', 'chrome'));
    }
  } catch (e) { /* 目录不存在就跳过 */ }
  for (const c of cands) if (c && fs.existsSync(c)) return c;
  return null;
}

const argv = process.argv.slice(2);
const json = argv.includes('--json');
const browser = findBrowser(argv.includes('--browser') ? argv[argv.indexOf('--browser') + 1] : null);
if (!browser) {
  console.error('未找到无头 Chromium。可用 --browser 指定，或设置 CHROME_BIN。');
  process.exit(2);
}

fs.mkdirSync(BUILD, { recursive: true });
const snippet = fs.readFileSync(path.join(__dirname, 'check-snippet.js'), 'utf8');
const deck = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
fs.writeFileSync(PROBE, deck.replace('</body>', '<script>' + snippet + '</scr' + 'ipt></body>'));

const res = cp.spawnSync(browser, [
  '--headless', '--no-sandbox', '--disable-gpu', '--hide-scrollbars',
  '--force-device-scale-factor=1', '--window-size=1600,900',
  '--virtual-time-budget=5000', '--dump-dom', 'file://' + PROBE + '?static=1'
], { encoding: 'utf8', maxBuffer: 1 << 28, timeout: 180000 });

if (res.error) { console.error('Chromium 启动失败：' + res.error.message); process.exit(2); }
const out = String(res.stdout || '').replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&amp;/g, '&');
const p0 = out.lastIndexOf('@@LAYOUT-BEGIN@@'), p1 = out.indexOf('@@LAYOUT-END@@', p0);
const m = p0 >= 0 && p1 > p0 ? [null, out.slice(p0 + '@@LAYOUT-BEGIN@@'.length, p1)] : null;
if (!m) { console.error('没有取到量测数据（dump 长度 ' + String(res.stdout || '').length + '）'); process.exit(2); }
const data = JSON.parse(m[1]);
let bad = 0;
const rows = data.pages.map(p => {
  const issues = p.issues || [];
  if (issues.length) bad++;
  return { i: p.i, id: p.id, title: p.title, bottom: p.bottom, top: p.top,
           issues: issues.slice(0, 8) };
});

if (json) {
  console.log(JSON.stringify(rows, null, 1));
} else {
  console.log('画布 1600×900 · 视口 ' + data.w + '×' + data.h + ' · 共 ' + rows.length + ' 页 · 越界 ' + bad + ' 页\n');
  for (const r of rows) {
    const sparse = !r.issues.length && r.bottom < 700;
    const mark = r.issues.length ? '✗' : (sparse ? '~' : '✓');
    let line = mark + ' ' + String(r.i).padStart(2, '0') + ' ' + (r.title || '').padEnd(12, ' ') +
      '  底边 ' + String(r.bottom).padStart(6) + '  顶边 ' + String(r.top).padStart(5);
    if (r.issues.length) line += '\n      ' + r.issues.map(x => x.t + ' ' + x.e + (x.px ? ' +' + x.px + 'px' : '')).join('\n      ');
    else if (sparse) line += '   版面偏空（底边 < 700）';
    console.log(line);
  }
}
process.exit(bad ? 1 : 0);
