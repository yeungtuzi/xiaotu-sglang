import json
import os, re
UP = "/root/lvllm/repos/sglang-src/python/sglang"
fork = set(l.strip() for l in open("tmp/fork_files.txt") if l.strip())
fork_mods = set(p[:-3].replace("/", ".") for p in fork if p.endswith(".py"))
seeds = [
 "srt/models/deepseek_v4.py","srt/models/deepseek_v4_nextn.py","srt/models/deepseek_v4_dspark.py",
 "srt/layers/attention/deepseek_v4_backend.py","srt/layers/attention/mqa_logits_utils.py",
 "srt/layers/attention/dsv4/indexer.py","srt/layers/attention/dsv4/metadata.py",
 "srt/layers/attention/dsv4/compressor_v2.py","srt/layers/attention/dsv4/compressor.py",
 "srt/layers/attention/dsv4/sparse_prefill_utils.py","srt/layers/attention/dsv4/dsv41_sparse.py",
 "srt/layers/engram.py","srt/layers/moe/mhc_post_fusion.py","srt/layers/quantization/mxfp8_input.py",
 "srt/mem_cache/dsv41_request_window.py","srt/configs/deepseek_v4.py","srt/configs/deepseek_v41.py",
]
for f in os.listdir(os.path.join(UP,"srt/layers/attention/dsv4/v41_indexer")):
    if f.endswith(".py"): seeds.append("srt/layers/attention/dsv4/v41_indexer/"+f)
pat = re.compile(r"^\s*(?:from|import)\s+(sglang\.[\w\.]+)")
def resolve(mod):
    p = os.path.join(UP, mod.replace("sglang.","",1).replace(".","/"))
    for cand in (p+".py", os.path.join(p,"__init__.py")):
        if os.path.exists(cand): return cand
    return None
seen=set(); queue=list(seeds)
while queue:
    rel = queue.pop()
    if rel in seen: continue
    seen.add(rel)
    path = os.path.join(UP, rel)
    if not os.path.exists(path): continue
    for line in open(path, errors="replace"):
        m = pat.match(line)
        if not m: continue
        cand = resolve(m.group(1))
        if not cand: continue
        relp = os.path.relpath(cand, UP)
        modname = relp[:-3].replace("/", ".")
        if modname in fork_mods: continue
        queue.append(relp)
allf = sorted(seen)
json.dump({"files": allf, "seeds": sorted(seeds)}, open("tmp/ds41_port_manifest.json","w"), indent=1)
print(len(allf), "files;", len(seeds), "seeds")
