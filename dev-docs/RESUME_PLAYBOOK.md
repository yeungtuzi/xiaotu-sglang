# 恢复 playbook（访问中断后第一件事）

> 背景：2026-11-26 10:20 起堡垒机会话无法落到 worker32093；worker 上 GPU 服务处于 down。
> 访问恢复后按顺序执行，全部命令经 `python3 tools/rc.py --host ...`（daemon 需先 READY）。

## 1. 确认访问

```bash
cd /root/lvllm/tmp/s5000-access
pgrep -x python3 -a | grep -F bssh_daemo        # 不应有残留
rm -f bssh.sock
(setsid nohup python3 bssh_daemon.py >> bssh_daemon.log 2>&1 &)
sleep 70 && timeout 20 python3 bssh_send.py 'hostname; nvidia-smi -L 2>/dev/null | head -2'
```

正常时应打印 `worker32093`。若仍只有 `READY` 而无输出，说明 TUI 未落到 shell —— 停手，找人工。

## 2. 重启服务（TP=2 + 默认最优配置）

```bash
python3 tools/rc.py --host --timeout 40 "docker exec sgl52run bash -c 'ps -eo pid,args | grep [s]glang.launch | cut -c1-25'"
# 用上面的 PID 逐个 kill -TERM，确认归零后：
python3 tools/rc.py --host --timeout 40 "docker exec sgl52run bash -c 'nohup env TAG=resume MINTOK=64 LOG=/h/probe/ds41f_resume.log bash /h/launch_ds41f_tp2.sh >/dev/null 2>&1 & echo started'"
# 约 5–6 分钟（首次 pin 270 GiB 时 45–60 s）
python3 tools/rc.py --host --timeout 40 "docker exec sgl52run bash -c 'curl -s -m 10 -o /dev/null -w \"health=%{http_code}\\n\" http://127.0.0.1:31010/health'"
```

`launch_ds41f.sh` 已默认开 `PIN_WEIGHTS_GB=200 / PIN_SCALES=1 / SPLIT_FAST=1`（J218），无需额外 env。

## 3. 验收基线（必须 ruler + 8192）

```bash
python3 tools/rc.py --host --timeout 40 "docker exec sgl52run bash -c 'cd /h && PYTHONPATH=/opt/py52 nohup bash -c \
  \"python3.10 -u ruler.py --ids /h/data/ids_src.json --len 70 100 --port 31010 > /h/probe/ruler_resume.log 2>&1; \
    python3.10 -u bench_prefill.py --ids /h/ids_20k.json --len 8192 --port 31010 --repeat 3 > /h/probe/bench_resume_8192.log 2>&1\" >/dev/null 2>&1 & echo ok'"
```

期望：ruler `VERDICT: PASS`（C1/C2=0、C3_69=0、C3_99=2.98e-8），8192 warm **≈397 tok/s**。

## 4. 接着做的事

1. **32768 崩溃**：同一服务先 16384 再 32768 复现；用 `QFNMX_MOE_SKIP=1` 对照，
   判断是 MoE 的 T 拆分还是 attention/KV 写入；必要时在 chunk 边界打点。
2. attention 的 ~200 ms/层：需要 kernel 级 profiler（MUSA event 已到极限）。
