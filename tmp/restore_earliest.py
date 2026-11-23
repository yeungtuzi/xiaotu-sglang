import glob, os, shutil
FORK = "/h/sgl-musa-0516/python"
dirs = sorted(glob.glob("/h/ds41_backup/*/"))
earliest = {}
for d in dirs:
    base = os.path.join(d, "sglang")
    if not os.path.isdir(base): continue
    for root, _, files in os.walk(base):
        for f in files:
            p = os.path.relpath(os.path.join(root, f), base)
            earliest.setdefault(p, os.path.join(root, f))
n = 0
for rel, src in earliest.items():
    shutil.copy2(src, os.path.join(FORK, "sglang", rel)); n += 1
print("restored from earliest backups:", n)
