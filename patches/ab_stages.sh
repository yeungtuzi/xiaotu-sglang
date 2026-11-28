#!/bin/bash
# J393：MLA 的 head_block / num_stages 干净 A/B（服务热切换，两个旋钮都是每次调用热读）
E=/h/probe/xts_env; T=/h/probe/mla_tune
run() {  # $1=tag $2=HB $3=stages
  sed -i "s/^MLA_HEAD_BLOCK=.*/MLA_HEAD_BLOCK=$2/" $E
  printf "4 $3 0 0\n" > $T
  cd /h
  PYTHONPATH=/opt/py52 timeout 220 python3.10 -u bench_prefill.py --ids /h/ids_20k.json \
    --len 8192 --port 31010 --repeat 2 > /h/probe/ab_st_$1.log 2>&1
  echo "### $1 (HB=$2 stages=$3)"
  grep trial /h/probe/ab_st_$1.log | tail -2
}
run hb4s2 4 2
run hb4s4 4 4
run hb8s4 8 4
sed -i "s/^MLA_HEAD_BLOCK=.*/MLA_HEAD_BLOCK=4/" $E
printf "4 2 0 0\n" > $T
echo AB_STAGES_DONE
