#!/usr/bin/env bash
# Run inside llmds-env. Takes over after existing schedulers/workers finish; GPUs are picked by free memory.
set -Eeuo pipefail
ROOT=/workspace/LLMDS
T=$ROOT/results/llm/teacher
export LLMDS_RUN_DIR=$ROOT/results/llm/paired
export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib VLLM_LOGGING_LEVEL=WARNING CUDA_DEVICE_ORDER=PCI_BUS_ID
R=$LLMDS_RUN_DIR
VPY=$ROOT/cache/vllm-venv/bin/python
mkdir -p "$R" "$R/progress" "$R/sft_data"
exec 9>"$R/pipeline.lock"
flock -n 9 || exit 1
exec >>"$R/pipeline.log" 2>&1
log() { printf '[%s] %s\n' "$(date -Iseconds)" "$*"; }
trap 'log "FAILED at line $LINENO (exit $?)"' ERR

wait_for_workers() {
  # Match the actual Python command lines, not this shell or grep.
  while ps -eo comm=,args= | awk -v pat="$1" '$1 ~ /^python/ && $0 ~ pat {found=1} END {exit !found}'; do
    sleep 60
  done
}

gpus_with() {  # min_free_gb max_count -> comma list (claimed), waiting until at least one GPU qualifies
  local g
  until g=$(python "$ROOT/gpu_pool.py" --min_free_gb "$1" --limit "$2" --claim) && [[ -n $g ]]; do sleep 60; done
  echo "$g"
}

synthetic() (
  cd "$ROOT/synthetic"
  log 'Tier A: waiting for existing synthetic schedulers'
  wait_for_workers ' (run_suite\.py|train\.py)( |$)'
  python run_suite.py --exp A1 A1L A3 A2 --gpus auto --per_gpu 2
  python - <<'PY'
from pathlib import Path
from run_suite import EXPS, RUNS
missing = [name for jobs in EXPS.values() for name, _, _ in jobs()
           if not (Path(RUNS) / name / 'metrics.json').is_file()]
if missing:
    raise SystemExit(f'Missing Tier A outputs: {missing}')
PY
  python analyze.py
  log 'Tier A complete'
)

real_models() (
  cd "$ROOT/llm"
  log 'Tier B: waiting for the existing teacher workers'
  wait_for_workers ' (gen_teacher\.py|progress\.py)( |$)'
  pids=()
  for s in 0 1; do
    if [[ ! -s "$T/gsm8k_train_think_shard$s.jsonl" ]]; then
      g=$(gpus_with 70 1)
      log "Teacher: generating missing 2-way shard $s on GPU $g (resumes from its partial file)"
      CUDA_VISIBLE_DEVICES=$g "$VPY" gen_teacher.py --split gsm8k_train --mode think --n 2 \
        --shard "$s" --num_shards 2 --out "$T" >>"$R/teacher_$s.log" 2>&1 &
      pids+=($!)
    fi
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  test "$rc" -eq 0
  python - "$T" <<'PY'
import sys
from pathlib import Path
from common import load_split, read_jsonl
p = Path(sys.argv[1])
expected = [r['id'] for r in load_split('gsm8k_train')]
paths = sorted(p.glob('gsm8k_train_think_shard*.jsonl'))
if paths != [p / f'gsm8k_train_think_shard{i}.jsonl' for i in range(2)]:
    raise SystemExit(f'Unexpected shard layout: {paths}')
for i, f in enumerate(paths):
    rows = read_jsonl(f)
    if sorted(r['id'] for r in rows) != sorted(expected[i::2]) or any(len(r['samples']) != 2 for r in rows):
        raise SystemExit(f'Incomplete or overlapping teacher coverage: {f}')
print(f'Teacher coverage verified: {len(expected)} questions')
PY
  test -s "$ROOT/results/llm/smoke/progress/progress_shard0.jsonl"
  if [[ ! -f "$R/progress/DONE" ]]; then
    rm -f "$R"/progress/progress_shard*.jsonl
    gs=$(gpus_with 16 6)
    IFS=, read -ra G <<<"$gs"
    log "Tier B: progress scoring, ${#G[@]} shards on GPUs $gs"
    pids=()
    for i in "${!G[@]}"; do
      CUDA_VISIBLE_DEVICES=${G[$i]} python progress.py --teacher_dir "$T" --shard "$i" --num_shards "${#G[@]}" \
        --out "$R/progress" >"$R/progress/$i.log" 2>&1 &
      pids+=($!)
    done
    rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    test "$rc" -eq 0
    touch "$R/progress/DONE"
  fi
  log 'Tier B: dataset build'
  python build_sft.py --axis all --teacher_dir "$T" --progress_dir "$R/progress" --out "$R/sft_data"
  log 'Tier B: 0.5B (17 conditions × 2 seeds) and 1.5B (7 conditions × 2 seeds), GPUs assigned by free memory'
  python run_llm_suite.py --student 0.5B --seeds 0,1 --gpus auto >>"$R/suite_0.5B.log" 2>&1 &
  p05=$!
  python run_llm_suite.py --student 1.5B --conds O,short,long,key_prog,short_E,vout,sys_r1 --seeds 0,1 \
    --gpus auto >>"$R/suite_1.5B.log" 2>&1 &
  p15=$!
  rc=0
  wait "$p05" || rc=1
  python analyze_llm.py --student 0.5B || rc=1
  wait "$p15" || rc=1
  python analyze_llm.py --student 1.5B || rc=1
  test "$rc" -eq 0
  log 'Tier B complete'
)

log 'Pipeline queued (dynamic GPU allocation)'
synthetic & a=$!
real_models & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if (( rc )); then log 'INCOMPLETE: inspect stage and worker logs'; exit 1; fi
log 'ALL_DONE'
