#!/usr/bin/env bash
# Follow-up experiments after the main pipeline. Run inside llmds-env; GPUs are picked by free memory.
set -Eeuo pipefail
ROOT=/workspace/LLMDS
export LLMDS_RUN_DIR=$ROOT/results/llm/paired
export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib VLLM_LOGGING_LEVEL=WARNING CUDA_DEVICE_ORDER=PCI_BUS_ID
# Each job otherwise starts ~one thread per core; the user's thread limit (4096) is shared by all jobs.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2 TOKENIZERS_PARALLELISM=false
R=$LLMDS_RUN_DIR
GPU_POOL=${LLMDS_GPU_POOL:-0,2,3,4,5}
exec 9>"$R/followup.lock"
flock -n 9 || exit 1
exec >>"$R/followup.log" 2>&1
log() { printf '[%s] %s\n' "$(date -Iseconds)" "$*"; }
trap 'log "FAILED at line $LINENO (exit $?)"' ERR

synthetic() (
  cd "$ROOT/synthetic"
  log 'Tier A follow-up: A1 seeds 3-4, error-rate ablation, A3 seeds 2-3, A3 on F-PW (3 seeds)'
  python run_suite.py --exp A1x Aerr A3x A3pw --gpus "$GPU_POOL" --per_gpu 1 --min_free_gb 24 >>"$ROOT/results/synthetic/suite_followup.log" 2>&1
  python analyze.py >/dev/null
  log 'Tier A follow-up complete'
)

suite() {  # name, run_llm_suite args...
  local name=$1; shift
  log "Tier B: $name started"
  python run_llm_suite.py --gpus "$GPU_POOL" "$@" >>"$R/suite_$name.log" 2>&1
  log "Tier B: $name finished"
}

real_models() (
  cd "$ROOT/llm"
  LONG=short,long,mix_long,key_prog,key_rand,key_anti,long_pw
  ABL=key_prog_g30,key_prog_g70,key_rand_g30,key_rand_g70,long_pw_l0,long_pw_l05,short_E_p30,long_tb,key_prog_tb
  rc=0
  suite reeval_0.5B --student 0.5B --conds "$LONG" --seeds 0,1 --eval_subdir eval_t12k --eval_max_tokens 12288 --save_text --prune_ckpt &
  p1=$!
  suite reeval_1.5B --student 1.5B --conds short,long,key_prog --seeds 0,1 --eval_subdir eval_t12k --eval_max_tokens 12288 --save_text --prune_ckpt &
  p2=$!
  suite ablation_0.5B --student 0.5B --conds "$ABL" --seeds 0,1 &
  p3=$!
  suite seed2_0.5B --student 0.5B --seeds 2 --prune_ckpt &
  p4=$!
  suite seed2_1.5B --student 1.5B --conds O,short,long,key_prog,short_E,vout,sys_r1 --seeds 2 --prune_ckpt &
  p5=$!
  for p in $p1 $p2 $p3 $p4 $p5; do wait "$p" || rc=1; done
  python analyze_llm.py --student 0.5B >/dev/null || rc=1
  python analyze_llm.py --student 1.5B >/dev/null || rc=1
  python analyze_followup.py >/dev/null || rc=1
  test "$rc" -eq 0
  log 'Tier B follow-up complete'
)

log 'Follow-up queued'
synthetic & a=$!
real_models & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if (( rc )); then log 'INCOMPLETE: inspect suite logs'; exit 1; fi
python "$ROOT/scripts/audit_followup.py"
log 'FOLLOWUP_DONE'
