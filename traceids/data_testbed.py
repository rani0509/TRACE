"""Feature caches for the hardware-testbed capture.

Every frame injected on the testbed ends with a 2-byte tag that identifies the
traffic class (benign or one of the five attacks). The tag gives labels that do
not depend on clock alignment; it is stripped before features are computed so
the models never see it. Features, window size and stride are identical to the
public pipeline (``data_public.py``).
"""
import os
import struct
from collections import Counter, deque

import numpy as np
from scapy.all import Ether

from .config import ATTACKS
from .features import (COMMON_STORED, STRIDE, WIN, Event, aero_features, eth_features,
                       event_payload, flow_ident, payload_window, transport_payload,
                       window_features)

TAGS = {0x4D46: "M_F", 0x4649: "F_I", 0x5049: "P_I", 0x4344: "C_D", 0x4352: "C_R"}
TAG_NORMAL = 0x0000


def pcap_frames(path):
    """Minimal classic-pcap reader (micro- or nanosecond timestamps) -> (ts, bytes)."""
    with open(path, "rb") as f:
        magic = f.read(24)[:4]
        fmt = {b"\xa1\xb2\xc3\xd4": ("!", 1e6), b"\xd4\xc3\xb2\xa1": ("<", 1e6),
               b"\xa1\xb2\x3c\x4d": ("!", 1e9), b"\x4d\x3c\xb2\xa1": ("<", 1e9)}
        if magic not in fmt:
            raise ValueError("not a classic pcap file")
        endian, res = fmt[magic]
        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            sec, sub, incl, _ = struct.unpack(endian + "IIII", hdr)
            data = f.read(incl)
            if len(data) < incl:
                break
            yield sec + sub / res, data


def strip_tag(frame):
    """-> (kind, attack, frame without tag); kind in {"ATK", "NORMAL", "UNTAGGED"}.
    AVTP frames (0x22f0) are padded from 50 to 60 bytes, so their tag sits at bytes 50-51;
    all other frames carry it in the last two bytes."""
    if len(frame) < 16:
        return "UNTAGGED", None, frame
    et = struct.unpack("!H", frame[12:14])[0]
    if et == 0x22F0 and len(frame) >= 52:
        v, clean = struct.unpack("!H", frame[50:52])[0], frame[:50]
    else:
        v, clean = struct.unpack("!H", frame[-2:])[0], frame[:-2]
    if v in TAGS:
        return "ATK", TAGS[v], clean
    if v == TAG_NORMAL:
        return "NORMAL", None, clean
    return "UNTAGGED", None, frame


def extract(pcap):
    pk, ev, lab, pay, atk = (deque(maxlen=WIN) for _ in range(5))
    out = {k: [] for k in ("Xcom", "Xeth", "Xpay", "Xaero", "y", "atk")}
    cnt = 0
    for ts, raw in pcap_frames(pcap):
        kind, a, clean = strip_tag(raw)
        y = 1 if kind == "ATK" else 0
        try:
            pkt = Ether(clean)
            pkt.time = ts
            e = Event(ts, flow_ident(pkt), event_payload(pkt), y)
            pl = transport_payload(pkt)
        except Exception:
            pkt = Ether(b"\x00" * 14)
            pkt.time = ts
            e, pl = Event(ts, 0, b"", y), b""
        pk.append(pkt); ev.append(e); lab.append(y); pay.append(pl); atk.append(a if y else None)
        cnt += 1
        if cnt >= WIN and (cnt - WIN) % STRIDE == 0:
            pc = list(pk)
            out["Xcom"].append(window_features(list(ev), known_ids=None)[:COMMON_STORED])
            out["Xeth"].append(eth_features(pc))
            out["Xpay"].append(payload_window(pay))
            out["Xaero"].append(aero_features(pc, [float(p.time) for p in pc]))
            yw = 1 if any(lab) else 0
            names = [x for x in atk if x]
            out["y"].append(yw)
            out["atk"].append(Counter(names).most_common(1)[0][0] if (yw and names) else "")
            if cnt % 200000 < STRIDE:
                print(f"  ...{cnt} frames, {len(out['y'])} windows", flush=True)
    out = {k: np.array(v) for k, v in out.items()}
    out["pos"] = np.arange(len(out["y"])) * STRIDE      # first frame of each window
    return out


def prepare(pcap, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    d = extract(pcap)
    print(f"windows={len(d['y'])} attack={int(d['y'].sum())}", flush=True)
    feats = ("Xcom", "Xeth", "Xpay", "Xaero", "pos")
    m = d["y"] == 0
    np.savez(os.path.join(cache_dir, "normal.npz"), **{k: d[k][m] for k in feats})
    for a in ATTACKS:
        m = d["atk"] == a
        np.savez(os.path.join(cache_dir, f"{a}.npz"), **{k: d[k][m] for k in feats})
        print(f"   {a}: {int(m.sum())} windows", flush=True)
