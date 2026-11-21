cd /home/mccuseradmin/s5000/xiaotu-llm
PYTHONPATH=/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python \
/root/.virtualenvs/sglang-default/bin/python scripts/bench_fixed_protocol.py \
  --port 31000 --model qfn-mxfp4 --dataset /home/mccuseradmin/s5000/qfn15k.jsonl \
  --timeout 1800 --salt --warmup 1 --conc 1 --n 4 --outlen 1024 \
  > /home/mccuseradmin/s5000/probe/final_1024.log 2>&1
echo EXIT=$? >> /home/mccuseradmin/s5000/probe/final_1024.log
