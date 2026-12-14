"""Fallback while GPU 5 is hung: once teacher shard 0 finishes on GPU 4, generate shard 1 there too.

The trailing ' gen_teacher.py' argument keeps resume_after_reset.sh waiting (it polls for python
processes whose command line contains gen_teacher.py), so it will not start shard 1 on GPU 5.
"""
import os
import subprocess
import time

T = "/workspace/LLMDS/results/llm/teacher"
while subprocess.run(["pgrep", "-f", "gen_teacher.py --split gsm8k_train --mode think --n 2 --shard 0"],
                     stdout=subprocess.DEVNULL).returncode == 0:
    time.sleep(30)
if not os.path.exists(f"{T}/gsm8k_train_think_shard1.jsonl"):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="4", TRITON_LIBCUDA_PATH="/usr/local/cuda/compat/lib",
               VLLM_LOGGING_LEVEL="WARNING")
    with open(f"{T}/log_gsm8k_train_think_shard1_gpu4.txt", "a") as log:
        subprocess.run(["/workspace/LLMDS/cache/vllm-venv/bin/python", "gen_teacher.py", "--split", "gsm8k_train",
                        "--mode", "think", "--n", "2", "--shard", "1", "--num_shards", "2", "--out", T],
                       cwd="/workspace/LLMDS/llm", env=env, stdout=log, stderr=subprocess.STDOUT)
