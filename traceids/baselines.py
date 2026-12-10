"""Baseline IDSs used for comparison.

* AutoGuard : Transformer encoder over payload byte bigrams (supervised).
* TOW-IDS   : CNN over wavelet (DWT) images of the payload bytes (supervised).
* AERO      : AERO multimodal window features (features.aero_features, 27 values)
              scored by the reconstruction error of an autoencoder trained on
              benign windows only (unsupervised). ``AEROFull`` is the full AERO
              encoder (three modality branches + point mapper) and is used only
              for the inference-cost measurement (run_cost.py).
"""
import numpy as np
import pywt
import torch
import torch.nn as nn

BIGRAM = 4096
WAVELETS = ["coif1", "db3", "rbio1.3"]
EP_AUTOGUARD, EP_TOWIDS, EP_AE = 100, 120, 250


class AutoGuardNet(nn.Module):
    def __init__(self, vocab=BIGRAM, dim=32, nhead=4, nlayers=2, maxlen=255):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.randn(1, maxlen + 1, dim) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, nhead, dim * 4, 0.1, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.head = nn.Linear(dim, 1)

    def forward(self, t):
        B, L = t.shape
        x = torch.cat([self.cls.expand(B, -1, -1), self.emb(t)], 1) + self.pos[:, :L + 1]
        return self.head(self.enc(x)[:, 0]).squeeze(1)


class TOWNet(nn.Module):
    def __init__(self, ch=3, size=8):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(16, 32, 3, padding=1), nn.ReLU())
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(32 * (size // 2) ** 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(1)


class AE(nn.Module):
    """Autoencoder used to score the AERO features."""
    def __init__(self, n):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, n))

    def forward(self, x):
        return self.dec(self.enc(x))


class AEROFull(nn.Module):
    """Full AERO encoder (T/P/S modality branches -> 704-d -> point mapper), cost measurement only."""
    def __init__(self, w=50):
        super().__init__()
        self.T_enc = nn.Sequential(nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.P_conv = nn.Sequential(nn.Conv1d(9, 9, 3, padding=1, groups=9), nn.Conv1d(9, 16, 1), nn.ReLU())
        self.P_dense = nn.Linear(16 * w, 576)
        self.S_enc = nn.Sequential(nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.mapper = nn.Sequential(nn.Linear(704, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16))

    def forward(self, T, P, S):
        h = torch.cat([self.T_enc(T), self.P_dense(self.P_conv(P).flatten(1)), self.S_enc(S)], 1)
        return self.mapper(h)


def payload_bigrams(Xp, maxlen=255):
    out = []
    for row in Xp:
        b = row.astype(np.int64)
        bg = ((b[:-1] * 256 + b[1:]) % BIGRAM)[:maxlen]
        out.append(np.pad(bg, (0, maxlen - len(bg))) if len(bg) < maxlen else bg)
    return np.array(out)


def payload_dwt(Xp, size=8):
    out = []
    n = int(np.sqrt(Xp.shape[1]))
    for row in Xp:
        img = row[:n * n].reshape(n, n) / 255.0
        ch = []
        for w in WAVELETS:
            ll, _ = pywt.dwt2(img, w)
            ll = ll[:size, :size]
            if ll.shape[0] < size or ll.shape[1] < size:
                ll = np.pad(ll, ((0, max(0, size - ll.shape[0])), (0, max(0, size - ll.shape[1]))))
            ch.append(ll[:size, :size])
        out.append(np.stack(ch))
    return np.array(out, dtype=np.float32)


def _tensor(X):
    return torch.tensor(X) if np.asarray(X).dtype == np.int64 else torch.tensor(X.astype(np.float32))


def fit_supervised(net, X, y, ep):
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y) - y.sum()) / max(1, y.sum())]))
    xt, yt = _tensor(X), torch.tensor(y, dtype=torch.float32)
    net.train()
    for _ in range(ep):
        opt.zero_grad()
        lf(net(xt), yt).backward()
        opt.step()
    return net


def fit_ae(net, X, ep=EP_AE):
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lf = nn.MSELoss()
    xt = torch.tensor(X.astype(np.float32))
    net.train()
    for _ in range(ep):
        opt.zero_grad()
        lf(net(xt), xt).backward()
        opt.step()
    return net


@torch.no_grad()
def predict(net, X, bs=None):
    """Attack probability; bs=None scores in one batch, otherwise in chunks of bs."""
    net.eval()
    xt = _tensor(X)
    if bs is None:
        return torch.sigmoid(net(xt)).numpy()
    out = [torch.sigmoid(net(xt[i:i + bs])).numpy() for i in range(0, len(xt), bs)]
    return np.concatenate(out) if out else np.zeros(0)


@torch.no_grad()
def ae_error(net, X):
    net.eval()
    x = torch.tensor(X.astype(np.float32))
    return ((net(x) - x) ** 2).mean(1).numpy()
