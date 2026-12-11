#!/usr/bin/env python3
"""Benign zonal traffic generator (run on the i.MX as root).

Sends an AVTP stream, gPTP (Sync/Follow_Up) and periodic CAN-over-UDP messages
concurrently. The attacks hide inside this same protocol space. Every stream
carries a monotonically increasing sequence number.

Usage: sudo python3 gen_normal.py --seconds 300 [--avtp-rate 1000]
"""
import argparse, time, itertools
import config as C, common as m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--avtp-rate", type=float, default=C.AVTP_RATE_HZ)
    ap.add_argument("--iface", default=C.IFACE)
    a = ap.parse_args()
    tx = m.Sender(a.iface)

    now = time.perf_counter
    t0 = now(); end = t0 + a.seconds
    # schedule entries: [next send time, interval, send function]
    sq = {"avtp": itertools.count(), "sync": itertools.count()}
    cz = {cid: itertools.count() for (cid, _, _) in C.CAN_PERIODIC}
    sched = []
    sched.append([t0, 1.0 / a.avtp_rate,
                  lambda: tx.send(m.avtp_frame(next(sq["avtp"])))])
    def _ptp():
        s = next(sq["sync"])
        tx.send(m.ptp_frame(0x0, s))          # Sync
        tx.send(m.ptp_frame(0x8, s))          # Follow_Up
    sched.append([t0, 1.0 / C.PTP_SYNC_HZ, _ptp])
    for (cid, per, data) in C.CAN_PERIODIC:
        sched.append([t0, per / 1000.0,
                      (lambda c, d: (lambda: tx.send(m.canudp_frame(c, d, next(cz[c])))))(cid, data)])

    sent = 0
    try:
        while now() < end:
            tnow = now()
            nxt = min(s[0] for s in sched)
            if nxt > tnow:
                time.sleep(min(nxt - tnow, 0.001))
                continue
            for s in sched:
                if s[0] <= tnow:
                    s[2](); sent += 1; s[0] += s[1]
                    # do not burst to catch up with a late schedule (one send per tick)
                    if s[0] < tnow: s[0] = tnow + s[1]
    except KeyboardInterrupt:
        pass
    finally:
        tx.close()
    print(f"[gen_normal] {sent} frames in {a.seconds}s")

if __name__ == "__main__":
    main()
