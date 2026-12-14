"""Verify all LLMDS follow-up products before accepting the completion marker."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))
from run_suite import EXPS

results = ROOT / "results"
paired = results / "llm" / "paired"
long_05 = "short long mix_long key_prog key_rand key_anti long_pw".split()
ablation = "key_prog_g30 key_prog_g70 key_rand_g30 key_rand_g70 long_pw_l0 long_pw_l05 short_E_p30 long_tb key_prog_tb".split()
main_05 = "O short long mix_long key_prog key_rand key_anti long_pw short_E short_E_mask vout vproc rand_r1 sys_r05 sys_r1 wrong wrong_ctrl".split()
main_15 = "O short long key_prog short_E vout sys_r1".split()
inventory = {}

for group in ("A1x", "Aerr", "A3x", "A3pw"):
    inventory[group] = [(results / "synthetic" / name / "metrics.json", ("summary", "per_split"))
                        for name, _, _ in EXPS[group]()]

for group, sub, model, conditions, seeds in (
    ("12k 0.5B", "eval_t12k", "0.5B", long_05, (0, 1)),
    ("12k 1.5B", "eval_t12k", "1.5B", "short long key_prog".split(), (0, 1)),
    ("Seed 2 0.5B", "eval", "0.5B", main_05, (2,)),
    ("Seed 2 1.5B", "eval", "1.5B", main_15, (2,)),
    ("Ablations 0.5B", "eval", "0.5B", ablation, (0, 1)),
):
    inventory[group] = [
        (paired / sub / model / f"{condition}_s{seed}.json", ("gsm8k_test", "svamp", "math500"))
        for condition in conditions for seed in seeds
    ]

def complete(path, fields):
    try:
        with path.open() as f:
            data = json.load(f)
        return all(field in data for field in fields)
    except (OSError, ValueError, TypeError):
        return False

errors = Counter()
for group, outputs in inventory.items():
    missing = [path for path, fields in outputs if not complete(path, fields)]
    errors[group] = len(missing)
    print(f"{group}: {len(outputs)-len(missing)}/{len(outputs)}")
    if os.environ.get("LLMDS_LIST_MISSING") == "1":
        for path in missing:
            print("  " + str(path.relative_to(ROOT)))
sys.exit(bool(sum(errors.values())))
