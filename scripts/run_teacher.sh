#!/usr/bin/env bash
# Teacher trace generation (Qwen3-8B, vLLM). Run inside the llmds-env container.
#   bash scripts/run_teacher.sh "4 5"
set -euo pipefail
cd "$(dirname "$0")/../llm"
GPUS=(${1:-4 5})
N=${#GPUS[@]}
PY=../cache/vllm-venv/bin/python
OUT=../results/llm/teacher
mkdir -p $OUT
export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib VLLM_LOGGING_LEVEL=WARNING

run_shards () {  # split mode n [extra]
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY gen_teacher.py --split $1 --mode $2 --n $3 --shard $i --num_shards $N --out $OUT ${4:-} \
      > $OUT/log_$1_$2_shard$i.txt 2>&1 &
  done
  wait
  grep -h "tok/s" $OUT/log_$1_$2_shard*.txt
}

run_shards gsm8k_train nothink 4
run_shards gsm8k_train think 2
run_shards gsm8k_test nothink 1 "--temperature 0.0"
echo TEACHER_DONE
