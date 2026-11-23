import json, os, shutil
FORK = "/h/sgl-musa-0516/python"
orig = set(l.strip() for l in open("/h/fork_files_orig.txt"))
man = json.load(open("/h/ds41_manifest_final.json"))
backups = ["/h/ds41_backup/20261124_065241", "/h/ds41_backup/20261124_065323"]
restored = 0
for rel in man["overwrite"]:
    dst = os.path.join(FORK, rel)
    for b in backups:
        src = os.path.join(b, "sglang", rel)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
            break
removed = 0
for rel in man["add"]:
    p = os.path.join(FORK, rel)
    if os.path.exists(p) and rel not in orig:
        os.remove(p); removed += 1
print("restored:", restored, "removed:", removed)
print("deepseek_v4.py lines:", sum(1 for _ in open(os.path.join(FORK,"sglang/srt/models/deepseek_v4.py"))))
