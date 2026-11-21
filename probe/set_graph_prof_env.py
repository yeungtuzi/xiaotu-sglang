p = "/home/mccuseradmin/s5000/probe/launch_full4.sh"
s = open(p).read()
if "QFNMX_GRAPH_PROF=1" not in s:
    s = s.replace("-e MCCL_PROTOS=2", "-e MCCL_PROTOS=2 -e QFNMX_GRAPH_PROF=1", 1)
    open(p, "w").write(s)
print("GRAPH_PROF env:", "QFNMX_GRAPH_PROF=1" in open(p).read())
