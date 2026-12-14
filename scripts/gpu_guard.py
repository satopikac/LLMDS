"""Keeps busy or faulty GPUs claimed so every scheduler skips them, including ones started before this guard.

A GPU is claimed while it is listed in results/.gpu_exclude (driver faults) or already runs MAX_PROCS compute
processes: jobs keep growing after they start, and five per card caused OOMs and vLLM start-up failures.
Exits once no follow-up driver script is running.
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_pool import EXCLUDE_FILE, claim  # noqa: E402

MAX_PROCS = 4
DRIVERS = ("followup.sh", "followup_retry.sh")


def smi(*query: str) -> list[list[str]]:
    p = subprocess.Popen(["nvidia-smi", *query, "--format=csv,noheader"], stdout=subprocess.PIPE, text=True)
    try:
        out, _ = p.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()  # nvidia-smi can block in D state on a hung driver; never wait on it
        return []
    return [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]


def drivers_running() -> bool:
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
        except OSError:
            continue
        if any(d in cmd for d in DRIVERS):
            return True
    return False


def main():
    while drivers_running():
        busy = set(open(EXCLUDE_FILE).read().split()) if os.path.exists(EXCLUDE_FILE) else set()
        index = {bus: idx for idx, bus in smi("--query-gpu=index,pci.bus_id")}
        procs = {}
        for (bus,) in smi("--query-compute-apps=gpu_bus_id"):
            procs[index.get(bus)] = procs.get(index.get(bus), 0) + 1
        busy |= {g for g, n in procs.items() if g is not None and n >= MAX_PROCS}
        for g in busy:
            claim(g)
        time.sleep(20)


if __name__ == "__main__":
    main()
