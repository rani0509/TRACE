"""Inference cost per window (Table 11): parameters, MACs (thop) and latency.

Latency: CPU, batch size 1, one thread; median of 5 repetitions, each the mean of
1,000 forward passes after 50 warm-up passes. Feature extraction is not included.
Run it on an otherwise idle machine.
"""
import time

import numpy as np
import torch

from traceids.baselines import AE, AEROFull, AutoGuardNet, TOWNet
from traceids.model import NC, NE, GateNet, MLP

torch.set_num_threads(1)
torch.manual_seed(0)
try:
    from thop import profile
except ImportError:
    profile = None


def n_params(*ms):
    return sum(p.numel() for m in ms for p in m.parameters())


def macs(m, inputs):
    if profile is None:
        return None
    with torch.no_grad():
        return int(profile(m.eval(), inputs=inputs, verbose=False)[0])


def bench(fn, warm=50, runs=1000, reps=5):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(runs):
            fn()
        t.append((time.perf_counter() - t0) / runs)
    return float(np.median(t))


can, eth, gate = MLP(NC).eval(), MLP(NE).eval(), GateNet(NC + NE).eval()
ag, tw, aero, ae = AutoGuardNet().eval(), TOWNet().eval(), AEROFull().eval(), AE(27).eval()
xc, xe, x16 = torch.randn(1, NC), torch.randn(1, NE), torch.randn(1, NC + NE)
tok, img = torch.randint(0, 4096, (1, 255)), torch.randn(1, 3, 8, 8)
aT, aP, aS, xa = torch.randn(1, 9), torch.randn(1, 9, 50), torch.randn(1, 9), torch.randn(1, 27)


@torch.no_grad()
def trace_forward():
    a, b, c = gate(x16)
    return a * can(xc) + b * eth(xe) + c


trace_macs = None if profile is None else macs(can, (xc,)) + macs(eth, (xe,)) + macs(gate, (x16,))
rows = [
    ("TRACE", n_params(can, eth, gate), trace_macs, trace_forward),
    ("AutoGuard", n_params(ag), macs(ag, (tok,)), torch.no_grad()(lambda: ag(tok))),
    ("TOW-IDS", n_params(tw), macs(tw, (img,)), torch.no_grad()(lambda: tw(img))),
    ("AERO", n_params(aero), macs(aero, (aT, aP, aS)), torch.no_grad()(lambda: aero(aT, aP, aS))),
    ("AERO-AE", n_params(ae), macs(ae, (xa,)), torch.no_grad()(lambda: ae(xa))),
]
print(f"{'Model':12}{'Params':>12}{'MACs/win':>14}{'Latency(us)':>14}")
for name, p, mc, fn in rows:
    print(f"{name:12}{p:>12,}{(f'{mc:,}' if mc is not None else 'n/a'):>14}{bench(fn) * 1e6:>14.2f}", flush=True)
print("\nAERO = full AERO encoder (reported in Table 11); AERO-AE = autoencoder used to score the "
      "AERO features in the detection experiments.")
