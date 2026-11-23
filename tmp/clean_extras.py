import os
FORK = "/h/sgl-musa-0516/python/sglang"
orig = set(l.strip() for l in open("/h/fork_files_orig.txt"))
cur = set()
for root, dirs, files in os.walk(FORK):
    if "__pycache__" in root: continue
    for f in files:
        if f.endswith(".py"):
            cur.add(os.path.relpath(os.path.join(root, f), FORK))
extra = sorted(cur - orig)
print("当前比原版多出:", len(extra))
for e in extra[:40]: print("  +", e)
for e in extra:
    os.remove(os.path.join(FORK, e))
print("已删除", len(extra))
