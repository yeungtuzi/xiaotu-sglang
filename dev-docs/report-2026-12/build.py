#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
report-2026-12 构建脚本。

输入：
  src/parts/*.html   分页正文（按文件名排序拼接，每页一个 <section class="slide">）
  src/style.css      设计体系
  src/app.js         运行时
  meta.json          标题、副标题、口径声明

输出：
  slides.html        拼接后的正文（可读，供 diff）
  pages.json         页码 → 标题 / 章节索引（由正文反推，永不过期）
  index.html         单文件交付物（CSS / JS 内联，可离线打开与打印）

设计约定与 repos/vllm-xiaotu-moe 的 deck 同源；差异见 src/app.js 头注。
"""
import json, os, re, sys, hashlib

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, 'src')
PARTS = os.path.join(SRC, 'parts')


def read(p):
    with open(p, encoding='utf-8') as f:
        return f.read()


def assemble_slides():
    files = sorted(f for f in os.listdir(PARTS) if f.endswith('.html'))
    if not files:
        sys.exit('no parts found in %s' % PARTS)
    chunks = [read(os.path.join(PARTS, f)).rstrip() for f in files]
    sys.stderr.write('parts: %s\n' % ', '.join(files))
    return '\n\n'.join(chunks) + '\n'


def main():
    meta = json.loads(read(os.path.join(ROOT, 'meta.json')))
    css = read(os.path.join(SRC, 'style.css'))
    js  = read(os.path.join(SRC, 'app.js'))
    slides = assemble_slides()

    # ---- 索引（从正文反推，不重复维护） ----
    pages = []
    for i, m in enumerate(re.finditer(r'<section class="slide[^"]*"\s+id="(s\d+)"(.*?)>', slides, re.S)):
        attrs = m.group(2)
        t = re.search(r'data-title="([^"]*)"', attrs)
        s = re.search(r'data-section="([^"]*)"', attrs)
        pages.append({'i': i, 'id': m.group(1),
                      'title': t.group(1) if t else '',
                      'section': s.group(1) if s else ''})
    if not pages:
        sys.exit('no <section class="slide"> parsed — check markup')

    with open(os.path.join(ROOT, 'slides.html'), 'w', encoding='utf-8') as f:
        f.write(slides)
    with open(os.path.join(ROOT, 'pages.json'), 'w', encoding='utf-8') as f:
        json.dump({'meta': meta, 'count': len(pages), 'pages': pages}, f,
                  ensure_ascii=False if sys.stdout.isatty() else True, indent=1)
        f.write('\n')

    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=1600, initial-scale=1"/>
<meta name="description" content="%(desc)s"/>
<meta name="generator" content="report-2026-12/build.py"/>
<title>%(title)s</title>
<style>
%(css)s
</style>
</head>
<body>
<div id="progress"></div>
<div id="app"><div id="stage">
%(slides)s
</div></div>
<div id="hud">
  <div id="brand">XIAOTU-SGLANG · TECH REPORT · 2026-12</div>
  <div id="crumb"></div>
  <div id="counter"></div>
  <div id="hint">← → 翻页 · F 全屏 · O 总览 · R 重放本页 · Esc 关闭</div>
</div>
<div id="overview"><h4>全 %(n)d 页 · 目录</h4><div id="ovList"></div></div>
<script>
%(js)s
</script>
</body>
</html>
""" % {'title': meta['title'], 'desc': meta['description'], 'css': css.rstrip(),
       'slides': slides.rstrip(), 'js': js.rstrip(), 'n': len(pages)}

    dst = os.path.join(ROOT, 'index.html')
    with open(dst, 'w', encoding='utf-8') as f:
        f.write(html)
    sys.stderr.write('index.html %d pages, %.0f KB, sha1 %s\n' % (
        len(pages), os.path.getsize(dst) / 1024.0,
        hashlib.sha1(html.encode('utf-8')).hexdigest()[:12]))


if __name__ == '__main__':
    main()
