"""Check that the block-level split shares no frame between train, validation and test.

python check_split.py --dataset public
"""
import argparse
import os

import numpy as np

from traceids.config import ATTACKS, WIN, load
from traceids.split import block_assign, win_split

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="public", choices=["public", "testbed"])
ap.add_argument("--cache", default="cache")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
a = ap.parse_args()
d = os.path.join(a.cache, a.dataset)
pos = {n: load(d, n)["pos"] for n in ["normal"] + ATTACKS}
ok = True
for seed in a.seeds:
    asg = block_assign(pos, seed)
    frames = {0: set(), 1: set(), 2: set()}
    line = []
    for c, p in pos.items():
        sp = win_split(p, asg)
        line.append(f"{c}:{len(sp[0])}/{len(sp[1])}/{len(sp[2])} (dropped {len(p) - sum(map(len, sp))})")
        for k in range(3):
            for s in np.asarray(p)[sp[k]]:
                frames[k].update(range(int(s), int(s) + WIN))
    ov = len(frames[0] & frames[1]) + len(frames[0] & frames[2]) + len(frames[1] & frames[2])
    ok &= ov == 0
    print(f"seed {seed}: frames shared between splits = {ov}\n   train/val/test windows  " + "  ".join(line))
print("OK" if ok else "OVERLAP FOUND")
