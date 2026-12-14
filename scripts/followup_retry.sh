#!/bin/bash
# Re-run followup.sh (finished jobs are skipped) until it reports FOLLOWUP_DONE; jobs can fail when GPU memory is contended.
L=/workspace/LLMDS/results/llm/paired/followup.log
while [ -d /proc/11260 ]; do sleep 60; done
for i in 1 2 3; do
  tail -n 1 $L | grep -q FOLLOWUP_DONE && exit 0
  echo "[$(date -Iseconds)] followup_retry: pass $i" >> $L
  /bin/bash --noprofile --norc /workspace/LLMDS/scripts/followup.sh
done
