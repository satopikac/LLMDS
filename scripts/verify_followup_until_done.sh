#!/usr/bin/env bash
set -u
cd "$HOME/LLMDS" || exit 1
exec 8>results/.followup_verify.lock
flock -n 8 || exit 0
exec >>results/followup_verify_20261213.log 2>&1
printf "[%s] Completion verifier started\n" "$(date -Iseconds)"
while kill -0 135471 2>/dev/null || ! flock -n results/llm/paired/followup.lock true; do
  sleep 60
done
for pass in 0 1 2; do
  if docker exec llmds-env python /workspace/LLMDS/scripts/audit_followup.py; then
    printf "[%s] All configured output files verified\n" "$(date -Iseconds)"
    exit 0
  fi
  if test "$pass" = 2; then
    docker exec -e LLMDS_LIST_MISSING=1 llmds-env python /workspace/LLMDS/scripts/audit_followup.py
    printf "[%s] Missing products remain after retry passes\n" "$(date -Iseconds)"
    exit 1
  fi
  printf "[%s] Follow-up pass for missing outputs\n" "$(date -Iseconds)"
  docker exec llmds-env /bin/bash --noprofile --norc /workspace/LLMDS/scripts/followup.sh || true
done

