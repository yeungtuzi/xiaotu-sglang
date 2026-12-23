B='cd /home/mccuseradmin/s5000/xiaotu-llm && PYTHONPATH=/home/mccuseradmin/s5000/sgl_deps:/home/mccuseradmin/s5000/sglang-qsa/python /root/.virtualenvs/sglang-default/bin/python scripts/bench_fixed_protocol.py --port 31000 --model qfn-mxfp4 --dataset /home/mccuseradmin/s5000/qfn15k.jsonl --timeout 900 --salt --conc 1'
echo "--- prefill 档（N=8）---"; docker exec sgltest bash -c "$B --n 2 --outlen 8" 2>&1 | tail -1
echo "--- decode 档（N=256）---"; docker exec sgltest bash -c "$B --n 1 --outlen 256" 2>&1 | tail -1
