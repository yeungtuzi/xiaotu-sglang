import json, os
FORK = "/h/sgl-musa-0516/python"
orig = set(l.strip() for l in open("/h/fork_files_orig.txt"))
man = json.load(open("/h/ds41_manifest_final.json"))
gone = 0
for rel in set(man["add"]) | set(man["overwrite"]):
    if rel in orig: continue
    p = os.path.join(FORK, rel)
    if os.path.exists(p):
        os.remove(p); gone += 1
# 清理空目录
for rel in set(man["add"]):
    d = os.path.dirname(os.path.join(FORK, rel))
    while d.startswith(FORK) and d != FORK:
        try:
            os.rmdir(d)
        except OSError:
            break
        d = os.path.dirname(d)
print("deleted:", gone)
