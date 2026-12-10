"""Seed loops shared by run_ablation.py and run_compare.py.

Per seed: pretrain the CAN branch, assign raw-frame blocks to train/val/test,
then for every attack and every label budget B draw B attack + B benign
training windows, train the models and evaluate them. Raw per-run metrics are
written to a JSON file after every seed.
"""
import glob
import json
import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from . import baselines as bl
from .config import ATTACKS, load
from .metrics import METRICS, all_metrics
from .model import ABLATION_MODELS, COM_KEEP, ETHR, build_models, pretrain_can
from .split import block_assign, split_attack, split_normal

BUDGETS = [1, 2, 4, 8, 16, 32, 64]
FIXED_BUDGET = 4                       # budget of the per-attack tables
COMPARE_MODELS = ["TRACE", "AutoGuard", "TOW-IDS", "AERO"]


def load_data(dataset, cache_root):
    """CAN pretraining windows always come from the public cache."""
    can = load(os.path.join(cache_root, "public"), "can")
    d = os.path.join(cache_root, dataset)
    normal = load(d, "normal")
    attacks = {a: load(d, a) for a in ATTACKS}
    return can["X"], can["y"], normal, attacks


def _empty(models):
    return {"budget": {m: {str(b): {k: [] for k in METRICS} for b in BUDGETS} for m in models},
            "per_attack": {m: {a: {k: [] for k in METRICS} for a in ATTACKS} for m in models}}


def _store(raw, m, b, atk, mm):
    for k in METRICS:
        raw["budget"][m][str(b)][k].append(mm[k])
        if b == FIXED_BUDGET:
            raw["per_attack"][m][atk][k].append(mm[k])


def _seed_loop(dataset, cache_root, s0, s1, out, models, per_attack_fn):
    Xcan, ycan, N, D = load_data(dataset, cache_root)
    sc_c = StandardScaler().fit(Xcan[:, COM_KEEP])
    NXc, NEU, NPOS = N["Xcom"][:, COM_KEEP], N["Xeth"][:, ETHR], N["pos"]
    print(f"[{dataset}] benign {len(NXc)}, CAN {len(Xcan)}, "
          + ", ".join(f"{a}:{len(D[a]['pos'])}" for a in ATTACKS) + f", seeds {s0}..{s1 - 1}", flush=True)
    raw = _empty(models)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for seed in range(s0, s1):
        torch.manual_seed(seed)
        np.random.seed(seed)
        can = pretrain_can(Xcan, ycan, sc_c)
        asg = block_assign({"normal": NPOS, **{a: D[a]["pos"] for a in ATTACKS}}, seed)
        for atk in ATTACKS:
            A = D[atk]
            if len(A["pos"]) < 10:
                continue
            rng = np.random.RandomState(seed)
            a_tr, a_va, a_te = split_attack(A["pos"], asg, rng)
            n_bud, n_gate, n_val, n_test = split_normal(NPOS, asg, rng)
            ctx = dict(can=can, sc_c=sc_c, N=N, NXc=NXc, NEU=NEU, A=A,
                       aXc=A["Xcom"][:, COM_KEEP], aEU=A["Xeth"][:, ETHR],
                       a_va=a_va, a_te=a_te, n_gate=n_gate, n_val=n_val, n_test=n_test,
                       y_val=np.r_[np.ones(len(a_va)), np.zeros(len(n_val))])
            per_attack_fn(ctx, a_tr, n_bud, rng, lambda m, b, mm: _store(raw, m, b, atk, mm))
        json.dump({"dataset": dataset, "seeds": [s0, seed + 1], "models": models, "raw": raw}, open(out, "w"))
        print(f"seed {seed} done", flush=True)


def _eval_sets(c):
    """(common, eth) features of validation / test-attack / test-benign windows."""
    aXc, aEU, NXc, NEU = c["aXc"], c["aEU"], c["NXc"], c["NEU"]
    val = (np.vstack([aXc[c["a_va"]], NXc[c["n_val"]]]), np.vstack([aEU[c["a_va"]], NEU[c["n_val"]]]))
    return val, (aXc[c["a_te"]], aEU[c["a_te"]]), (NXc[c["n_test"]], NEU[c["n_test"]])


def run_ablation(dataset, cache_root, s0, s1, out):
    def per_attack(c, a_tr, n_bud, rng, store):
        val, tatt, tnrm = _eval_sets(c)
        for b in BUDGETS:
            if b > len(a_tr) or b > len(n_bud):
                continue
            pa, pn = rng.choice(a_tr, b, False), rng.choice(n_bud, b, False)
            S = build_models(c["can"], c["sc_c"], c["aXc"], c["aEU"], c["NXc"], c["NEU"], pa, pn, c["n_gate"])
            for m in ABLATION_MODELS:
                store(m, b, all_metrics(S[m](*val), c["y_val"], S[m](*tatt), S[m](*tnrm)))
    _seed_loop(dataset, cache_root, s0, s1, out, ABLATION_MODELS, per_attack)


def run_compare(dataset, cache_root, s0, s1, out, pred_bs=None):
    def per_attack(c, a_tr, n_bud, rng, store):
        val, tatt, tnrm = _eval_sets(c)
        N, A, a_va, a_te, n_val, n_test = c["N"], c["A"], c["a_va"], c["a_te"], c["n_val"], c["n_test"]
        aPy, Npay, aAe, Nae = A["Xpay"], N["Xpay"], A["Xaero"], N["Xaero"]
        py_val = np.vstack([aPy[a_va], Npay[n_val]])
        bg = [bl.payload_bigrams(x) for x in (py_val, aPy[a_te], Npay[n_test])]
        dw = [bl.payload_dwt(x) for x in (py_val, aPy[a_te], Npay[n_test])]
        # AERO: autoencoder trained on the benign training windows (no attack labels),
        # so its scores do not depend on the budget.
        sae = StandardScaler().fit(Nae[c["n_gate"]])
        ae = bl.fit_ae(bl.AE(Nae.shape[1]), sae.transform(Nae[c["n_gate"]]))
        ae_s = [bl.ae_error(ae, sae.transform(x)) for x in (np.vstack([aAe[a_va], Nae[n_val]]), aAe[a_te], Nae[n_test])]
        for b in BUDGETS:
            if b > len(a_tr) or b > len(n_bud):
                continue
            pa, pn = rng.choice(a_tr, b, False), rng.choice(n_bud, b, False)
            yb = np.r_[np.ones(b), np.zeros(b)]
            S = build_models(c["can"], c["sc_c"], c["aXc"], c["aEU"], c["NXc"], c["NEU"], pa, pn, c["n_gate"])
            tr = S["TRACE"]
            store("TRACE", b, all_metrics(tr(*val), c["y_val"], tr(*tatt), tr(*tnrm)))
            py_b = np.vstack([aPy[pa], Npay[pn]])
            ag = bl.fit_supervised(bl.AutoGuardNet(), bl.payload_bigrams(py_b), yb, bl.EP_AUTOGUARD)
            p = [bl.predict(ag, x, pred_bs) for x in bg]
            store("AutoGuard", b, all_metrics(p[0], c["y_val"], p[1], p[2]))
            tw = bl.fit_supervised(bl.TOWNet(), bl.payload_dwt(py_b), yb, bl.EP_TOWIDS)
            p = [bl.predict(tw, x, pred_bs) for x in dw]
            store("TOW-IDS", b, all_metrics(p[0], c["y_val"], p[1], p[2]))
            store("AERO", b, all_metrics(ae_s[0], c["y_val"], ae_s[1], ae_s[2]))
    _seed_loop(dataset, cache_root, s0, s1, out, COMPARE_MODELS, per_attack)


def load_results(pattern):
    """Merge raw JSON files (e.g. one per seed range) -> (raw dict, number of seeds)."""
    def merge(a, b):
        return a + b if isinstance(a, list) else {k: merge(a[k], b[k]) for k in a}
    R, n = None, 0
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        n += d["seeds"][1] - d["seeds"][0]
        R = d["raw"] if R is None else merge(R, d["raw"])
    return R, n
