#!/bin/bash
# rgpu.sh —— 直连 GPU 宿主执行命令（替代 tools/rc.py 的持久 daemon 路径）。
#
# 背景（2026-11-29）：DSH 重启后本机 /dev/pts 无法再分配 PTY（openpty → ENODEV），
# bssh_daemon 用的 pexpect 起不来，rc.py 全部失败。而 `ssh -F /root/lvllm/tmp/sshcfg gpu`
# 是**直连**（36.102.215.18:3063，走密钥、不经堡垒机 TUI），不需要 PTY。
#
# 用法：
#   tools/rgpu.sh 'ls /h'                # 容器 sgl52run 内
#   tools/rgpu.sh --host 'uptime'        # 宿主
# 用 SSH 多路复用（ControlMaster）复用同一条连接，避免频繁登录。
set -euo pipefail
MUX=/root/lvllm/tmp/ssh-mux-%r@%h:%p
SSH=(ssh -F /root/lvllm/tmp/sshcfg -o BatchMode=yes -o ConnectTimeout=20
     -o ControlMaster=auto -o "ControlPath=$MUX" -o ControlPersist=900 gpu)
if [ "${1:-}" = "--host" ]; then
  shift
  exec "${SSH[@]}" "$*"
else
  # 容器内的命令需要正确转义：整体交给远端 bash -c 处理
  exec "${SSH[@]}" "docker exec sgl52run bash -c $(printf '%q' "$*")"
fi
