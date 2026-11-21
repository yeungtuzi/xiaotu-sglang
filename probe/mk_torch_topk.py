"""生成 launch_torch_topk.sh：在 launch_pair.sh 基础上加 QFNMX_QSA_TORCH_TOPK=1。"""
p = "/home/mccuseradmin/s5000/probe/launch_pair.sh"
s = open(p).read()
if "QFNMX_QSA_TORCH_TOPK" not in s:
    assert "-e QFNMX_PLE_NGRAM=3" in s, "anchor missing"
    s = s.replace("-e QFNMX_PLE_NGRAM=3", "-e QFNMX_PLE_NGRAM=3 -e QFNMX_QSA_TORCH_TOPK=1", 1)
open("/home/mccuseradmin/s5000/probe/launch_torch_topk.sh", "w").write(s)
print("written, has flag:", "QFNMX_QSA_TORCH_TOPK=1" in s)
