#!/bin/bash
# Second pass over the follow-up synthetic suite once the first scheduler exits; picks up jobs that failed (e.g. CUDA OOM).
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
cd /workspace/LLMDS/synthetic
while [ -d /proc/11305 ]; do sleep 60; done
echo "[$(date -Iseconds)] synthetic retry pass started" >> ../results/llm/paired/followup.log
python run_suite.py --exp A1x Aerr A3x A3pw --gpus auto --per_gpu 2 >> ../results/synthetic/suite_followup.log 2>&1
python analyze.py >> ../results/synthetic/suite_followup.log 2>&1
echo "[$(date -Iseconds)] synthetic retry pass done" >> ../results/llm/paired/followup.log
