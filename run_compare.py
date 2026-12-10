"""TRACE vs. AutoGuard, TOW-IDS and AERO.

public : Tables 7, 8 and 10      python run_compare.py --dataset public  --seeds 0 30
testbed: Table 9                 python run_compare.py --dataset testbed --seeds 0 30
AutoGuard/TOW-IDS training is the slow part; split the seeds over several processes if needed.
"""
import argparse

from traceids.experiment import run_compare

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", required=True, choices=["public", "testbed"])
ap.add_argument("--seeds", nargs=2, type=int, default=[0, 30], metavar=("START", "END"))
ap.add_argument("--tag", default="")
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="results")
a = ap.parse_args()
s0, s1 = a.seeds
# The testbed test sets are large, so baseline scores are computed in chunks of 512 windows.
run_compare(a.dataset, a.cache, s0, s1, f"{a.out}/compare_{a.dataset}_s{s0}-{s1}{a.tag}.json",
            pred_bs=512 if a.dataset == "testbed" else None)
