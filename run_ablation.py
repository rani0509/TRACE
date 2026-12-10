"""Structural ablation of TRACE (Table 5, public dataset).

python run_ablation.py --seeds 0 30                 # one process
python run_ablation.py --seeds 0 10 --tag a         # or split the seeds over several processes
"""
import argparse

from traceids.experiment import run_ablation

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seeds", nargs=2, type=int, default=[0, 30], metavar=("START", "END"))
ap.add_argument("--dataset", default="public", choices=["public", "testbed"])
ap.add_argument("--tag", default="")
ap.add_argument("--cache", default="cache")
ap.add_argument("--out", default="results")
a = ap.parse_args()
s0, s1 = a.seeds
run_ablation(a.dataset, a.cache, s0, s1, f"{a.out}/ablation_{a.dataset}_s{s0}-{s1}{a.tag}.json")
