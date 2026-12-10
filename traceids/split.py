"""Block-level train/validation/test split.

The raw frame stream is cut into contiguous blocks of BLOCK frames *before*
windowing. Each block is assigned to train / validation / test (6:2:2,
separately for every owner class, so each class keeps the 6:2:2 ratio). A
window that straddles two blocks with different assignments is dropped, so
no frame is shared between splits.
"""
import numpy as np

from .config import WIN

BLOCK = 1000
TRAIN, VAL, TEST = 0, 1, 2
N_BUDGET_POOL = 300   # benign training windows the labelled budget is drawn from


def block_assign(pos_by_class, seed):
    """pos_by_class: {"normal": pos, attack: pos, ...} (first frame of every window).
    The owner of a block is the attack with most windows in it, else "normal".
    Returns {block id: TRAIN/VAL/TEST}."""
    rng = np.random.RandomState(100000 + seed)
    cnt = {}
    for c, p in pos_by_class.items():
        b, k = np.unique(np.asarray(p) // BLOCK, return_counts=True)
        for bb, kk in zip(b.tolist(), k.tolist()):
            cnt.setdefault(bb, {})[c] = kk
    owner = {}
    for bb, d in cnt.items():
        att = {c: k for c, k in d.items() if c != "normal"}
        owner.setdefault(max(att, key=att.get) if att else "normal", []).append(bb)
    asg = {}
    for o in sorted(owner):
        bl = np.array(sorted(owner[o]))
        n = len(bl)
        perm = rng.permutation(n)
        ntr, nva = int(round(.6 * n)), int(round(.2 * n))
        for i, j in enumerate(perm):
            asg[int(bl[j])] = TRAIN if i < ntr else (VAL if i < ntr + nva else TEST)
    return asg


def win_split(pos, asg):
    """Window indices per split; windows spanning differently assigned blocks are dropped."""
    pos = np.asarray(pos)
    b0, b1 = pos // BLOCK, (pos + WIN - 1) // BLOCK
    s0 = np.array([asg[int(b)] for b in b0])
    s1 = np.array([asg.get(int(b), asg[int(a)]) for a, b in zip(b0, b1)])
    ok = s0 == s1
    return [np.where(ok & (s0 == k))[0] for k in (TRAIN, VAL, TEST)]


def split_attack(pos, asg, rng):
    """-> (train pool, val, test) window indices of one attack class."""
    tr, va, te = win_split(pos, asg)
    return rng.permutation(tr), va, te


def split_normal(pos, asg, rng):
    """-> (budget pool, gate/AE training, val, test) benign window indices.
    The labelled budget draws from the first N_BUDGET_POOL training windows; the
    remaining benign training windows train the fusion gate (and the AERO AE)."""
    tr, va, te = win_split(pos, asg)
    tr = rng.permutation(tr)
    nb = min(N_BUDGET_POOL, len(tr) // 2)
    return tr[:nb], tr[nb:], va, te
