"""TRACE: CAN-pretrained branch + Ethernet branch, fused by a learned logit-level gate.

    s(x) = alpha(x) * z_can(x) + beta(x) * z_eth(x) + b(x),   alpha, beta >= 0

* CAN branch: MLP on the 7 common features, pretrained on CAN and frozen.
* Ethernet branch: MLP on the 9 Ethernet-specific features, trained on the
  labelled budget (B attack + B benign windows).
* Gate: small MLP on all 16 features, trained on the budget attacks and the
  benign training windows (benign traffic is assumed to be plentiful).

build_models() also returns the ablation variants of the paper.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from .config import COMMON_FEATURE_NAMES, ETH_FEATURE_NAMES

COM_KEEP = [1, 2, 3, 5, 6, 7, 8]          # common features used by TRACE (of the 9 stored)
ETHR = [0, 1, 2, 3, 4, 6, 8, 9, 10]       # Ethernet features used by TRACE (of the 19 stored)
NC, NE = len(COM_KEEP), len(ETHR)
COM_NAMES = [COMMON_FEATURE_NAMES[i] for i in COM_KEEP]
ETH_NAMES = [ETH_FEATURE_NAMES[i] for i in ETHR]
EPOCHS = 250

ABLATION_MODELS = ["CAN_only", "Eth_only", "Single_scratch", "Single_finetune",
                   "Random_frozen", "TRACE_dual", "TRACE"]


class MLP(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)       # logit


class GateNet(nn.Module):
    def __init__(self, nin):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nin, 16), nn.ReLU(), nn.Linear(16, 3))

    def forward(self, x):
        o = self.net(x)
        return F.softplus(o[:, 0]), F.softplus(o[:, 1]), o[:, 2]      # alpha, beta, bias


def fit(net, X, y, ep=EPOCHS):
    """Full-batch Adam with class-balanced BCE."""
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y) - y.sum()) / max(1, y.sum())]))
    xt, yt = torch.tensor(X.astype(np.float32)), torch.tensor(y, dtype=torch.float32)
    net.train()
    for _ in range(ep):
        opt.zero_grad()
        lf(net(xt), yt).backward()
        opt.step()
    return net


def warm_start(single, can):
    """Copy the CAN-pretrained MLP into a 16-input MLP (common-feature columns + upper layers)."""
    with torch.no_grad():
        single.net[0].weight[:, :NC].copy_(can.net[0].weight)
        single.net[0].bias.copy_(can.net[0].bias)
        for i in (2, 4):
            single.net[i].weight.copy_(can.net[i].weight)
            single.net[i].bias.copy_(can.net[i].bias)
    return single


@torch.no_grad()
def logits(net, X):
    net.eval()
    return net(torch.tensor(X.astype(np.float32))).numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_gate(gate, Xp, zcp, zep, Xn, zcn, zen, ep=300):
    """Train the gate with weighted BCE on the fused logit (attacks up-weighted to balance)."""
    t = lambda a: torch.tensor(a.astype(np.float32))
    Xp, zcp, zep, Xn, zcn, zen = map(t, (Xp, zcp, zep, Xn, zcn, zen))
    opt = torch.optim.Adam(gate.parameters(), 2e-3)
    pw = len(Xn) / max(1, len(Xp))
    y = torch.cat([torch.ones(len(Xp)), torch.zeros(len(Xn))])
    w = torch.cat([torch.full((len(Xp),), pw), torch.ones(len(Xn))])
    gate.train()
    for _ in range(ep):
        opt.zero_grad()
        ap, bp, cp = gate(Xp)
        an, bn, cn = gate(Xn)
        z = torch.cat([ap * zcp + bp * zep + cp, an * zcn + bn * zen + cn])
        F.binary_cross_entropy_with_logits(z, y, weight=w).backward()
        opt.step()
    return gate


@torch.no_grad()
def gate_score(gate, X, zc, ze):
    gate.eval()
    a, b, c = gate(torch.tensor(X.astype(np.float32)))
    return a.numpy() * zc + b.numpy() * ze + c.numpy()


def confidence_fusion(pc, pe):
    """Probability-level fusion weighted by each branch's confidence |p - 0.5| (TRACE-dual)."""
    c1, c2 = np.abs(pc - .5), np.abs(pe - .5)
    w = c1 / (c1 + c2 + 1e-8)
    return w * pc + (1 - w) * pe


def pretrain_can(Xcan, ycan, sc_c, ep=EPOCHS):
    return fit(MLP(NC), sc_c.transform(Xcan[:, COM_KEEP]), ycan, ep)


def build_models(can, sc_c, aXc, aEU, NXc, NEU, pa, pn, n_gate, ep=EPOCHS):
    """Train every model on one labelled budget.

    can   : CAN-pretrained MLP;  sc_c: scaler fitted on CAN common features
    aXc/NXc: common features (COM_KEEP) of attack / benign windows
    aEU/NEU: Ethernet features (ETHR) of attack / benign windows
    pa, pn : budget indices (attack, benign);  n_gate: benign indices for the gate
    Returns {model name: score function(common, eth) -> scores}.
    """
    yb = np.r_[np.ones(len(pa)), np.zeros(len(pn))]
    Eb = np.vstack([aEU[pa], NEU[pn]])
    se = StandardScaler().fit(Eb) if Eb.std() > 0 else None
    sce = (lambda X: se.transform(X)) if se is not None else (lambda X: X)
    Cb = sc_c.transform(np.vstack([aXc[pa], NXc[pn]]))

    eth = fit(MLP(NE), sce(Eb), yb, ep)
    Xsingle = np.hstack([Cb, sce(Eb)])
    single = fit(MLP(NC + NE), Xsingle, yb, ep)                       # no CAN knowledge
    single_ft = fit(warm_start(MLP(NC + NE), can), Xsingle, yb, ep)   # CAN warm start, fine-tuned

    Xin = lambda Cc, Eu: np.hstack([sc_c.transform(Cc), sce(Eu)])
    zc = lambda Cc: logits(can, sc_c.transform(Cc))
    ze = lambda Eu: logits(eth, sce(Eu))
    Xp, Xn = Xin(aXc[pa], aEU[pa]), Xin(NXc[n_gate], NEU[n_gate])
    gate = fit_gate(GateNet(NC + NE), Xp, zc(aXc[pa]), ze(aEU[pa]), Xn, zc(NXc[n_gate]), ze(NEU[n_gate]))

    # Control: same architecture, CAN branch randomly initialised and frozen (no pretraining).
    can_rand = MLP(NC)
    zcr = lambda Cc: logits(can_rand, sc_c.transform(Cc))
    gate_r = fit_gate(GateNet(NC + NE), Xp, zcr(aXc[pa]), ze(aEU[pa]), Xn, zcr(NXc[n_gate]), ze(NEU[n_gate]))

    return {
        "CAN_only": lambda Cc, Eu: zc(Cc),
        "Eth_only": lambda Cc, Eu: ze(Eu),
        "Single_scratch": lambda Cc, Eu: logits(single, Xin(Cc, Eu)),
        "Single_finetune": lambda Cc, Eu: logits(single_ft, Xin(Cc, Eu)),
        "TRACE_dual": lambda Cc, Eu: confidence_fusion(sigmoid(zc(Cc)), sigmoid(ze(Eu))),
        "Random_frozen": lambda Cc, Eu: gate_score(gate_r, Xin(Cc, Eu), zcr(Cc), ze(Eu)),
        "TRACE": lambda Cc, Eu: gate_score(gate, Xin(Cc, Eu), zc(Cc), ze(Eu)),
    }
