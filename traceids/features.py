"""Window-level feature extraction shared by CAN and Automotive Ethernet.

Every frame is first reduced to a protocol-agnostic ``Event`` (timestamp,
identifier, payload, label). Count-based windows of ``WIN`` frames
(stride ``STRIDE``) are then turned into fixed-size feature vectors:

* common features (CAN and Ethernet): identifier and timing statistics,
* Ethernet-specific features: Layer-2 protocol mix and header diversity,
* raw payload bytes (input of the AutoGuard / TOW-IDS baselines),
* AERO multimodal features (protocol transitions, payload, timing statistics).
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scapy.all import Dot1Q, Ether, IP, TCP, UDP

from .config import COMMON_FEATURE_NAMES, ETH_FEATURE_NAMES, LMAX, STRIDE, WIN  # noqa: F401

ETYPE_PTP = 0x88F7
ETYPE_MRP = 0x88F5
ETYPE_AVTP = 0x22F0
ETYPES_AVTP = {0x22F0, 0x22EA}


@dataclass
class Event:
    ts: float        # timestamp in seconds
    ident: int       # CAN ID, or hashed Ethernet flow key
    payload: bytes
    label: int       # 0 = benign, 1 = attack


# --------------------------------------------------------------------------
# Common features (shared by CAN and Ethernet)
# --------------------------------------------------------------------------
# window_features() returns all 14 values of config.COMMON_FEATURE_NAMES; the caches keep the first 9
# (COMMON_STORED) and TRACE uses the 7 listed in model.COM_KEEP.
N_COMMON = len(COMMON_FEATURE_NAMES)
COMMON_STORED = 9


def _shannon(counts) -> float:
    """Shannon entropy normalised by log2(k), so the value lies in [0, 1]."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    p = np.array([c / total for c in counts if c > 0])
    h = -np.sum(p * np.log2(p))
    k = len(p)
    return float(h / np.log2(k)) if k > 1 else 0.0


def window_features(events, known_ids: set | None = None) -> np.ndarray:
    """Common feature vector (14 values, see COMMON_FEATURE_NAMES) of one window."""
    n = len(events)
    if n == 0:
        return np.zeros(N_COMMON, dtype=np.float64)

    ids = [e.ident for e in events]
    ts = np.array([e.ts for e in events], dtype=np.float64)

    id_counts = Counter(ids)
    n_unique = len(id_counts)
    id_entropy = _shannon(list(id_counts.values()))
    max_id_share = max(id_counts.values()) / n
    if known_ids:
        unseen_ratio = sum(1 for i in ids if i not in known_ids) / n
    else:
        unseen_ratio = 0.0

    if n >= 2:
        iats = np.diff(np.sort(ts))
        iats = iats[iats >= 0]
        if len(iats) == 0:
            iats = np.array([0.0])
    else:
        iats = np.array([0.0])
    span = float(ts.max() - ts.min())
    msgs_per_sec = n / span if span > 1e-9 else float(n)

    all_bytes = bytearray()
    per_msg_entropy = []
    for e in events:
        if e.payload:
            all_bytes.extend(e.payload)
            per_msg_entropy.append(_shannon(list(Counter(e.payload).values())))
    if all_bytes:
        arr = np.frombuffer(bytes(all_bytes), dtype=np.uint8).astype(np.float64)
        payload_mean = float(arr.mean() / 255.0)
        payload_std = float(arr.std() / 255.0)
        zero_ratio = float(np.mean(arr == 0.0))
        ff_ratio = float(np.mean(arr == 255.0))
        byte_entropy = float(np.mean(per_msg_entropy)) if per_msg_entropy else 0.0
    else:
        payload_mean = payload_std = zero_ratio = ff_ratio = byte_entropy = 0.0

    return np.array([
        float(n), float(n_unique), id_entropy, max_id_share, unseen_ratio,
        float(np.mean(iats)), float(np.std(iats)), float(np.min(iats)), msgs_per_sec,
        byte_entropy, payload_mean, payload_std, zero_ratio, ff_ratio,
    ], dtype=np.float64)


def windowize(events, win: int = WIN, stride: int = STRIDE, known_ids: set | None = None):
    """Count-based sliding windows over an event stream.
    A window is labelled 1 if it contains at least one attack event."""
    X, y = [], []
    for start in range(0, len(events) - win + 1, stride):
        chunk = events[start:start + win]
        X.append(window_features(chunk, known_ids=known_ids))
        y.append(1 if any(e.label == 1 for e in chunk) else 0)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


# --------------------------------------------------------------------------
# Ethernet frame helpers
# --------------------------------------------------------------------------
def flow_ident(pkt) -> int:
    """Ethernet counterpart of a CAN ID: hash of (src, dst, ethertype, VLAN,
    first 4 bytes of the L2 payload, e.g. the AVTP stream / PTP message type)."""
    parts = []
    if Ether in pkt:
        e = pkt[Ether]
        parts += [e.src, e.dst]
        etype = e.type
    else:
        etype = 0
    vlan = -1
    if Dot1Q in pkt:
        vlan = int(pkt[Dot1Q].vlan)
        etype = int(pkt[Dot1Q].type)
    parts += [str(etype), str(vlan)]
    raw = bytes(pkt.payload.payload) if hasattr(pkt.payload, "payload") else b""
    if not raw:
        raw = bytes(pkt.payload) if hasattr(pkt, "payload") else b""
    parts.append(raw[:4].hex())
    return zlib.crc32("|".join(parts).encode()) & 0x7FFFFFFF   # deterministic across runs


def event_payload(pkt) -> bytes:
    """Innermost payload, capped at 64 bytes so Ethernet payloads stay comparable to CAN."""
    try:
        raw = bytes(pkt.payload.payload)
        if not raw:
            raw = bytes(pkt.payload)
    except Exception:
        raw = bytes(pkt) if pkt else b""
    return raw[:64]


def transport_payload(pkt) -> bytes:
    """Payload above the highest parsed layer (UDP/TCP, else VLAN, else Ethernet)."""
    if pkt.haslayer(UDP):
        return bytes(pkt[UDP].payload)
    if pkt.haslayer(TCP):
        return bytes(pkt[TCP].payload)
    if pkt.haslayer(Dot1Q):
        return bytes(pkt[Dot1Q].payload)
    if Ether in pkt:
        return bytes(pkt[Ether].payload)
    return b""


def etype_vlan(pkt):
    vlan = pkt[Dot1Q].vlan if pkt.haslayer(Dot1Q) else 0
    et = pkt[Dot1Q].type if pkt.haslayer(Dot1Q) else (pkt[Ether].type if Ether in pkt else 0)
    return int(et), int(vlan)


# --------------------------------------------------------------------------
# Ethernet-specific features (config.ETH_FEATURE_NAMES; TRACE uses the 9 in model.ETHR)
# --------------------------------------------------------------------------


def l2_mix_features(meta) -> np.ndarray:
    """meta: list of (ethertype, vlan) for the frames of a window -> 8 values."""
    n = len(meta)
    if n == 0:
        return np.zeros(8, dtype=np.float64)
    etypes = [m[0] for m in meta]
    vlans = [m[1] for m in meta]
    ec = Counter(etypes)
    tot = sum(ec.values())
    p = np.array([c / tot for c in ec.values()])
    ent = float(-(p * np.log2(p)).sum() / np.log2(len(p))) if len(p) > 1 else 0.0
    base = ec.most_common(1)[0][0]
    nonbase = sum(1 for e in etypes if e != base) / n
    ptp = sum(1 for e in etypes if e == ETYPE_PTP) / n
    avtp = sum(1 for e in etypes if e in ETYPES_AVTP) / n
    mrp = sum(1 for e in etypes if e == ETYPE_MRP) / n
    sw = sum(1 for i in range(1, n) if vlans[i] != vlans[i - 1]) / max(1, n - 1)
    rare_thr = max(1, int(0.01 * n))
    rare = sum(1 for e in etypes if ec[e] <= rare_thr) / n
    return np.array([float(len(ec)), ent, nonbase, ptp, avtp, mrp, sw, rare], dtype=np.float64)


def _entropy(c) -> float:
    t = sum(c.values())
    if t == 0:
        return 0.0
    if len(c) <= 1:
        return 0.0
    return -sum((v / t) * math.log(v / t + 1e-12) for v in c.values()) / math.log(len(c) + 1e-12)


def header_features(pkts) -> np.ndarray:
    """11 values: MAC (3), IP (2), port (2), AVTP (2) and PTP (2) statistics."""
    sm, dm, si, di, dp = Counter(), Counter(), Counter(), Counter(), Counter()
    avtp_seqs, avtp_streams, ptp_corrs, ptp_types = [], Counter(), [], Counter()
    n = len(pkts)
    for pkt in pkts:
        if Ether not in pkt:
            continue
        e = pkt[Ether]
        sm[e.src] += 1
        dm[e.dst] += 1
        et = pkt[Dot1Q].type if pkt.haslayer(Dot1Q) else e.type
        raw = bytes(pkt[Dot1Q].payload) if pkt.haslayer(Dot1Q) else bytes(e.payload)
        if pkt.haslayer(IP):
            si[pkt[IP].src] += 1
            di[pkt[IP].dst] += 1
        if pkt.haslayer(UDP):
            dp[pkt[UDP].dport] += 1
        elif pkt.haslayer(TCP):
            dp[pkt[TCP].dport] += 1
        if et == ETYPE_AVTP and len(raw) >= 12:
            avtp_seqs.append(raw[2])
            avtp_streams[raw[4:12].hex()] += 1
        if et == ETYPE_PTP and len(raw) >= 16:
            ptp_types[raw[0] & 0x0F] += 1
            ptp_corrs.append(int.from_bytes(raw[8:16], "big"))
    if len(avtp_seqs) >= 2:
        avtp_seq_gap = float(np.mean(np.diff(avtp_seqs) % 256 != 1))
        avtp_stream_ent = _entropy(avtp_streams)
    else:
        avtp_seq_gap = avtp_stream_ent = 0.0
    if len(ptp_corrs) >= 2:
        ptp_corr_var = float(np.std(ptp_corrs)) / (abs(np.mean(ptp_corrs)) + 1)
        ptp_type_ent = _entropy(ptp_types)
    else:
        ptp_corr_var = ptp_type_ent = 0.0
    return np.array([
        len(sm) / max(1, n), _entropy(sm), len(dm) / max(1, n),
        len(si) / max(1, n), len(di) / max(1, n),
        _entropy(dp), len(dp) / max(1, n),
        avtp_seq_gap, avtp_stream_ent,
        ptp_corr_var, ptp_type_ent,
    ], dtype=np.float32)


def eth_features(pkts) -> np.ndarray:
    """All 19 Ethernet-specific features of a window (ETH_FEATURE_NAMES order)."""
    return np.concatenate([l2_mix_features([etype_vlan(p) for p in pkts]), header_features(pkts)])


def payload_window(payloads) -> np.ndarray:
    """First LMAX bytes of the concatenated window payloads (zero-padded)."""
    arr = np.frombuffer(b"".join(payloads)[:LMAX], dtype=np.uint8).astype(np.float32)
    return np.pad(arr, (0, LMAX - len(arr))) if len(arr) < LMAX else arr


# --------------------------------------------------------------------------
# AERO multimodal features (27 values)
# --------------------------------------------------------------------------
try:
    from scipy.stats import skew as _skew
except ImportError:
    def _skew(x):
        x = np.asarray(x)
        m, s = x.mean(), x.std()
        return 0.0 if s == 0 else float(((x - m) ** 3).mean() / s ** 3)


def _proto_id(pkt) -> int:
    if Ether not in pkt:
        return 2
    et = pkt[Dot1Q].type if pkt.haslayer(Dot1Q) else pkt[Ether].type
    if et == ETYPE_AVTP:
        return 0
    if et == ETYPE_PTP:
        return 1
    return 2


def _aero_payload_bytes(pkt, j=34, n=9):
    raw = bytes(pkt[Ether]) if Ether in pkt else b""
    arr = np.frombuffer(raw[j:j + n], dtype=np.uint8).astype(np.float32) / 255.0
    return np.pad(arr, (0, n - len(arr))) if len(arr) < n else arr


def aero_features(pkts, ts) -> np.ndarray:
    """AERO inputs: protocol transition matrix (3x3), mean payload bytes (9),
    per-protocol inter-arrival statistics (3x3) -> 27 values."""
    N = 3
    pids = [_proto_id(p) for p in pkts]
    T = np.zeros((N, N))
    for i in range(len(pids) - 1):
        T[pids[i], pids[i + 1]] += 1
    if T.sum() > 0:
        T = T / T.sum()
    pays = np.array([_aero_payload_bytes(p) for p in pkts])
    P = pays.mean(0) if len(pays) > 0 else np.zeros(9)
    S = np.zeros((N, 3))
    for pid in range(N):
        pts = [ts[i] for i in range(len(pkts)) if pids[i] == pid]
        if len(pts) >= 3:
            iats = np.diff(sorted(pts))
            iats = iats[iats > 0]
            if len(iats) >= 2:
                S[pid, 0] = np.log10(np.mean(iats) + 1e-9)
                S[pid, 1] = np.log10(np.std(iats) + 1e-9)
                S[pid, 2] = _skew(iats) if len(iats) > 2 else 0
    return np.concatenate([T.flatten(), P, S.flatten()])
