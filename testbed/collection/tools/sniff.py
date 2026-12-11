#!/usr/bin/env python3
"""Minimal sniffer to find the S32K MAC/IP without tcpdump.
Prints every unique (source MAC, EtherType, source IP) received on the interface.
Reset or power-cycle the S32K while it runs; its boot ARP/frames show the MAC and IP.

Usage: sudo python3 tools/sniff.py --iface end0 --seconds 30
"""
import argparse, socket, struct, time

ET = {0x0800: "IPv4", 0x0806: "ARP", 0x86dd: "IPv6", 0x88f7: "gPTP", 0x22f0: "AVTP", 0x8100: "VLAN"}

def mac(b): return ":".join("%02x" % x for x in b)
def ip(b):  return ".".join(str(x) for x in b)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="end0")
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))
    s.bind((a.iface, 0)); s.settimeout(1.0)
    seen = {}
    end = time.time() + a.seconds
    print(f"[sniff] {a.iface} {a.seconds}s - reset or power-cycle the S32K now...")
    while time.time() < end:
        try: fr = s.recv(2048)
        except socket.timeout: continue
        if len(fr) < 14: continue
        src = mac(fr[6:12]); et = struct.unpack("!H", fr[12:14])[0]
        sip = ""
        if et == 0x0800 and len(fr) >= 34: sip = ip(fr[26:30])
        elif et == 0x0806 and len(fr) >= 28: sip = ip(fr[28:32]) + "(ARP sender)"
        key = (src, et)
        if key not in seen:
            seen[key] = sip
            print(f"  src={src}  {ET.get(et, hex(et)):5}  {sip}")
    s.close()
    print("\n[sniff] unique senders:")
    for (src, et), sip in sorted(seen.items()):
        print(f"  {src}  {ET.get(et, hex(et))}  {sip}")

if __name__ == "__main__":
    main()
