#!/bin/bash
# launch_ds41f_tp2.sh —— ds41f TP=2 启动（GPU1+GPU2，双 rank）。
#
# 与 launch_ds41f.sh 的唯一差别：GPU 列表为 "1,2"，并导出 TP=2。
# 注意：可见卡集合由 launch_ds41f.sh 里的 `export MUSA_VISIBLE_DEVICES="$GPU"`
# 决定，所以这里必须改 **GPU**，不能只改 MUSA_VISIBLE_DEVICES（后者会被覆盖）。
#
# ⛔ GPU0 属其他 agent，禁止加入可见列表。
set -u

export GPU="${GPU:-1},${GPU2:-2}"
export TP=2
exec bash /h/launch_ds41f.sh
