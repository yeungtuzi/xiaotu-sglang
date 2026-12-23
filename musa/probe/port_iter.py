"""qwen4 闭包移植迭代器（自动补齐模块与符号）。

策略：
  1) No module named 'sglang.X'      -> 从 fork 拷 X 目录或 X.py
  2) cannot import name 'N' from PKG -> 先试拷 PKG/N.py 或 PKG/N/；
                                        否则从 fork 的 PKG.py 抽取 N 的定义块追加过去
日志: /home/mccuseradmin/s5000/tmp/port_iter.log
"""
import os
import re
import shutil
import subprocess
import sys

SRC = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
PY = "/root/.virtualenvs/sglang-default/bin/python"
LOG = "/home/mccuseradmin/s5000/tmp/port_iter.log"
TARGET = "sglang.srt.models.qwen4_exp"
MAX_IT = 80


def log(msg):
    with open(LOG, "a") as f:
        f.write(str(msg).rstrip() + "\n")


def try_import():
    env = dict(os.environ)
    env["PYTHONPATH"] = "/home/mccuseradmin/s5000/sgl-musa-0516/python"
    env.setdefault("MUSA_VISIBLE_DEVICES", "1")
    p = subprocess.run([PY, "-c", f"import {TARGET}"], capture_output=True, text=True,
                       env=env, timeout=900)
    return p.returncode, (p.stderr or "") + (p.stdout or "")


def rel_of(mod):
    return mod[len("sglang."):].replace(".", "/")


def extract_symbol(text, sym):
    m = re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(sym)}\b", text, re.M)
    if not m:
        return None
    rest = text[m.start():]
    m2 = re.search(r"^(?:async\s+def|def|class)\s+\w+|^@\w+", rest[1:], re.M)
    end = len(rest) if not m2 else 1 + m2.start()
    return rest[:end].rstrip() + "\n"


def handle_name(name, pkg):
    base = rel_of(pkg)
    for cand in (os.path.join(base, name + ".py"), os.path.join(base, name)):
        s, d = os.path.join(SRC, cand), os.path.join(DST, cand)
        if os.path.exists(s) and not os.path.exists(d):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copytree(s, d) if os.path.isdir(s) else shutil.copyfile(s, d)
            return f"copied {cand}"
    for pkg_py in (base + ".py", os.path.join(base, "__init__.py")):
        s, d = os.path.join(SRC, pkg_py), os.path.join(DST, pkg_py)
        if not os.path.isfile(s):
            continue
        src_txt = open(s).read()
        block = extract_symbol(src_txt, name)
        if block:
            dst_txt = open(d).read() if os.path.exists(d) else ""
            if not re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(name)}\b", dst_txt, re.M):
                if not os.path.exists(d):
                    continue
                open(d, "w").write(dst_txt.rstrip() + "\n\n\n" + block)
                return f"appended symbol {name} to {pkg_py}"
    # 兜底：在 fork 全树找定义该符号的文件，追加过去并在包 __init__ 里再导出
    g = subprocess.run(["grep", "-rln", f"def {name}(", SRC], capture_output=True, text=True)
    cands = [x for x in (g.stdout or "").splitlines() if x.endswith(".py")]
    if cands:
        src_file = cands[0]
        rel = os.path.relpath(src_file, SRC)
        dst_file = os.path.join(DST, rel)
        block = extract_symbol(open(src_file).read(), name)
        if block and os.path.exists(dst_file):
            txt = open(dst_file).read()
            if not re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(name)}\b", txt, re.M):
                open(dst_file, "w").write(txt.rstrip() + "\n\n\n" + block)
        elif block:
            os.makedirs(os.path.dirname(dst_file), exist_ok=True)
            shutil.copyfile(src_file, dst_file)
        init = os.path.join(DST, base, "__init__.py")
        if os.path.exists(init):
            modpath = rel[:-3].replace("/", ".")
            line = f"from sglang.{modpath} import {name}"
            itxt = open(init).read()
            if line not in itxt:
                open(init, "a").write("\n" + line + "\n")
        return f"relocated {name} from {rel} + re-export"
    return None


def handle_module(mod):
    rel = rel_of(mod)
    for s, d, kind in ((os.path.join(SRC, rel), os.path.join(DST, rel), "dir"),
                       (os.path.join(SRC, rel + ".py"), os.path.join(DST, rel + ".py"), "file")):
        if os.path.exists(s) and not os.path.exists(d):
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copytree(s, d) if kind == "dir" else shutil.copyfile(s, d)
            return f"copied {rel}{'' if kind=='dir' else '.py'}"
    return None


def main():
    open(LOG, "w").close()
    for it in range(1, MAX_IT + 1):
        rc, out = try_import()
        if rc == 0:
            log(f"[{it}] IMPORT_OK")
            return 0
        tail = "\n".join(out.strip().splitlines()[-6:])
        m2 = re.search(r"cannot import name '([^']+)' from '([^']+)'", out)
        if m2:
            name, pkg = m2.group(1), m2.group(2)
            if pkg.startswith("sglang."):
                res = handle_name(name, pkg)
                if res:
                    log(f"[{it}] {res}")
                    continue
            log(f"[{it}] UNMAPPED name {name} from {pkg}")
            log(tail)
            return 1
        m = re.search(r"No module named '([^']+)'", out)
        if m and m.group(1).startswith("sglang."):
            res = handle_module(m.group(1))
            if res:
                log(f"[{it}] {res}")
                continue
            log(f"[{it}] UNMAPPED module {m.group(1)}")
            log(tail)
            return 1
        log(f"[{it}] OTHER ERROR")
        log(tail)
        return 2
    log("MAX_ITER")
    return 3


if __name__ == "__main__":
    sys.exit(main())
