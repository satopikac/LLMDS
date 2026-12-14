#!/bin/sh
# Keeps the GPUs listed in results/.gpu_exclude claimed, so schedulers started before the exclude list existed skip them too.
R=/workspace/LLMDS/results
while [ -s $R/.gpu_exclude ]; do
  for g in $(cat $R/.gpu_exclude); do touch $R/.gpu_claims/$g; done
  sleep 30
done
