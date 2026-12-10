"""Feature caches for the public datasets.

* CAN (pretraining): HCRL Car-Hacking ``gear_dataset.csv``.
* Automotive Ethernet: TOW-IDS test capture
  (``Automotive_Ethernet_with_Attack_original_10_17_20_04_test.pcap`` + ``y_test.csv``).

Each Ethernet cache file holds, per window: ``Xcom`` (9 common features),
``Xeth`` (19 Ethernet features), ``Xpay`` (256 payload bytes), ``Xaero``
(27 AERO features) and ``pos`` (index of the window's first frame in the
capture, used by the block-level split in ``split.py``).
"""
import csv
import os

import numpy as np
from scapy.all import PcapReader

from .features import (COMMON_STORED, STRIDE, WIN, Event, aero_features, eth_features,
                       event_payload, flow_ident, payload_window, transport_payload,
                       window_features, windowize)

from .config import ATTACKS, load  # noqa: F401
CONTEXT = 3000          # benign frames read before/after each attack segment
NORMAL_MAX = 155000     # benign windows are taken from the first NORMAL_MAX frames
CAN_MAX_ROWS = 200000


def load_can_csv(path, max_rows=CAN_MAX_ROWS):
    """HCRL Car-Hacking csv: timestamp, id(hex), dlc, data bytes..., flag (T=injected, R=normal)."""
    events = []
    with open(path, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            try:
                ts, ident, dlc = float(parts[0]), int(parts[1], 16), int(parts[2])
            except ValueError:
                continue
            payload = bytearray()
            for tok in parts[3:3 + dlc]:
                tok = tok.strip()
                if len(tok) == 2:
                    try:
                        payload.append(int(tok, 16))
                    except ValueError:
                        pass
            events.append(Event(ts, ident, bytes(payload), 1 if parts[-1].strip() == "T" else 0))
    return events


def extract_can_windows(can_csv):
    ev = load_can_csv(can_csv)
    X, y = windowize(ev, WIN, STRIDE, known_ids={e.ident for e in ev if e.label == 0})
    return X[:, :COMMON_STORED], y


def read_labels(label_csv):
    """Per-frame attack type from TOW-IDS y_*.csv (row: index, binary label, type)."""
    with open(label_csv) as f:
        return np.array([r[2].strip() if len(r) >= 3 else "Normal" for r in csv.reader(f) if r])


def extract_ethernet_windows(pcap, types, attack=None):
    """Windows over one frame range of the capture.

    attack=None: frames [0, NORMAL_MAX), only benign windows are kept.
    attack=X   : frames around the attack-X segment (+-CONTEXT), only windows that
                 contain at least one attack frame are kept.
    """
    if attack is None:
        i0, i1 = 0, NORMAL_MAX
    else:
        idx = np.where(types == attack)[0]
        if len(idx) == 0:
            raise ValueError(f"label '{attack}' not found")
        i0, i1 = max(0, idx[0] - CONTEXT), idx[-1] + CONTEXT
    pkts, evs, labs, pays, tss = [], [], [], [], []
    reader = PcapReader(pcap)
    for i, pkt in enumerate(reader):
        if i < i0:
            continue
        if i >= i1:
            break
        lab = 0 if (i < len(types) and types[i] == "Normal") else 1
        pkts.append(pkt)
        labs.append(lab)
        pays.append(transport_payload(pkt))
        tss.append(float(pkt.time))
        try:
            evs.append(Event(float(pkt.time), flow_ident(pkt), event_payload(pkt), lab))
        except Exception:
            evs.append(Event(0, 0, b"", lab))
    reader.close()
    known = {e.ident for e in evs if e.label == 0}
    out = {k: [] for k in ("Xcom", "Xeth", "Xpay", "Xaero", "pos", "y")}
    for st in range(0, len(pkts) - WIN + 1, STRIDE):
        pc = pkts[st:st + WIN]
        out["Xcom"].append(window_features(evs[st:st + WIN], known_ids=known)[:COMMON_STORED])
        out["Xeth"].append(eth_features(pc))
        out["Xpay"].append(payload_window(pays[st:st + WIN]))
        out["Xaero"].append(aero_features(pc, tss[st:st + WIN]))
        out["pos"].append(i0 + st)
        out["y"].append(1 if any(labs[st:st + WIN]) else 0)
    out = {k: np.array(v) for k, v in out.items()}
    keep = out["y"] == (0 if attack is None else 1)
    return {k: v[keep] for k, v in out.items() if k != "y"}


def prepare(pcap, label_csv, can_csv, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, "can.npz")
    if not os.path.exists(p):
        print("CAN windows ...", flush=True)
        X, y = extract_can_windows(can_csv)
        np.savez(p, X=X, y=y)
    types = read_labels(label_csv)
    for name in ["normal"] + ATTACKS:
        p = os.path.join(cache_dir, f"{name}.npz")
        if os.path.exists(p):
            continue
        print(f"{name} windows ...", flush=True)
        d = extract_ethernet_windows(pcap, types, None if name == "normal" else name)
        np.savez(p, **d)
        print(f"   {name}: {len(d['pos'])} windows", flush=True)

