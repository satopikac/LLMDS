"""Pick GPUs by free memory so several schedulers can share the node.

    python gpu_pool.py --min_free_gb 20 --limit 6     # prints e.g. "4,5"
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time

CLAIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", ".gpu_claims")
CLAIM_TTL = 180  # seconds a freshly started job may take to allocate its memory
EXCLUDE_FILE = os.path.join(os.path.dirname(CLAIM_DIR), ".gpu_exclude")  # GPUs with driver faults (Xid), one per line


def free_memory() -> dict[str, float]:
    """GPU index -> free GiB; empty if nvidia-smi fails or hangs."""
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        out, _ = p.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        # During driver recovery nvidia-smi sits in uninterruptible sleep; waiting on it would hang us too.
        p.kill()
        return {}
    free = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[1].replace(".", "", 1).isdigit():
            free[parts[0]] = float(parts[1]) / 1024
    return free


def disk_free_gb(path: str = CLAIM_DIR) -> float:
    while not os.path.exists(path):
        path = os.path.dirname(path)
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def user_threads() -> int:
    """Threads owned by this user (RLIMIT_NPROC counts threads; near the limit, fork and thread creation fail)."""
    uid, n = os.getuid(), 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                st = f.read()
        except OSError:
            continue
        if f"\nUid:\t{uid}\t" in st:
            n += int(st.split("\nThreads:\t", 1)[1].split("\n", 1)[0])
    return n


def claim(gpu: str) -> None:
    """Mark a GPU as just assigned so other schedulers skip it until the new job's memory shows up."""
    os.makedirs(CLAIM_DIR, exist_ok=True)
    with open(os.path.join(CLAIM_DIR, str(gpu)), "w") as f:
        f.write(str(os.getpid()))


def recently_claimed() -> set[str]:
    if not os.path.isdir(CLAIM_DIR):
        return set()
    now = time.time()
    return {g for g in os.listdir(CLAIM_DIR) if now - os.path.getmtime(os.path.join(CLAIM_DIR, g)) < CLAIM_TTL}


def pick(min_free_gb: float, pool=None, exclude=(), limit=None, mine=()) -> list[str]:
    """GPUs with at least min_free_gb free, most free first, skipping GPUs another scheduler just claimed.

    `mine` lists GPUs this caller claimed itself; their claims do not block it.
    """
    free = free_memory()
    busy = recently_claimed() - set(mine)
    if os.path.exists(EXCLUDE_FILE):
        busy |= set(open(EXCLUDE_FILE).read().split())
    gpus = [g for g in sorted(free, key=free.get, reverse=True)
            if free[g] >= min_free_gb and g not in exclude and g not in busy and (pool is None or g in pool)]
    return gpus[:limit]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_free_gb", type=float, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--claim", action="store_true", help="mark the printed GPUs as taken")
    args = ap.parse_args()
    gpus = pick(args.min_free_gb, limit=args.limit)
    if args.claim:
        for g in gpus:
            claim(g)
    print(",".join(gpus))
