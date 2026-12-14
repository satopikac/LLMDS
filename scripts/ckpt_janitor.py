"""Delete student weights once no queued evaluation needs them; runs while follow-up jobs are alive.

A checkpoint's weights go when its main evaluation exists and, for the long-CoT re-evaluation set, the 12k
evaluation exists too. Result files must be older than GRACE so the scheduler's own --prune_ckpt has run first.
"""
import glob
import os
import subprocess
import time

P = "/workspace/LLMDS/results/llm/paired"
LOG = "/workspace/LLMDS/results/cleanup_20261213.log"
GRACE, PERIOD = 300, 300
REEVAL = {("0.5B", c) for c in "short long mix_long key_prog key_rand key_anti long_pw".split()}
REEVAL |= {("1.5B", c) for c in "short long key_prog".split()}


def done(path):
    return os.path.exists(path) and time.time() - os.path.getmtime(path) > GRACE


def sweep():
    for w in glob.glob(f"{P}/ckpt/*/*/model.safetensors"):
        student, tag = w.split("/")[-3:-1]
        cond = tag.rsplit("_s", 1)[0]
        if not done(f"{P}/eval/{student}/{tag}.json"):
            continue
        if (student, cond) in REEVAL and not done(f"{P}/eval_t12k/{student}/{tag}.json"):
            continue
        size = os.path.getsize(w)
        os.remove(w)
        with open(LOG, "a") as f:
            f.write(f"[{time.strftime('%F %T')}] janitor: weights of {student}/{tag} ({size / 2**30:.1f} GiB)\n")


def active():
    out = subprocess.run(["pgrep", "-f", "followup|run_llm_suite.py"], capture_output=True, text=True).stdout
    return bool(out.strip())


idle = 0
while idle < 3:
    sweep()
    idle = 0 if active() else idle + 1
    time.sleep(PERIOD)
sweep()
