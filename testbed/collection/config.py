"""Testbed configuration.

Topology: i.MX 8M Plus (EVN, switch port 1) -- TP-Link TL-SG105E -- S32K344 (IVN, port 3);
capture on a PC at port 2 (port mirroring). CAN pretraining uses the public HCRL data,
nothing is collected on CAN here.

Design principles
  - Attacks reuse legitimate identifiers (MAC, AVTP stream_id, CAN ID) so that they hide in
    the same protocol space as benign traffic (masquerade).
  - Labels are a 2-byte trailing tag that the feature extractor strips before computing
    features (clock-independent labelling).
  - Every attack has four intensity levels (1 = stealthy ... 4 = blatant).
"""

IFACE = "end0"                       # i.MX interface connected to switch port 1 (see: ls /sys/class/net)

# ---- legitimate device identifiers ----
TALKER_MAC   = "00:04:9f:09:69:8b"   # i.MX end0 MAC (benign talker and gPTP grandmaster)
LISTENER_MAC = "10:11:22:77:77:77"   # S32K344 MAC (netifcfg.c hwaddr)
GM_MAC       = "00:04:9f:09:69:8b"   # gPTP grandmaster (the i.MX)

# multicast
PTP_MCAST  = "01:80:c2:00:00:0e"     # gPTP (IEEE 802.1AS)
AVTP_MCAST = "91:e0:f0:00:00:01"     # AVB dynamic multicast range (91:e0:f0)

# IP/UDP (CAN-over-Ethernet transport), S32K subnet 192.168.0.0/24
TALKER_IP   = "192.168.0.100"        # i.MX (attacker), any address in the S32K subnet
LISTENER_IP = "192.168.0.200"        # S32K344 IP (netifcfg.c ip_addr)
CANUDP_DPORT = 20000
CANUDP_SPORT = 20001
CANUDP_MAGIC = b"CAN1"               # 0x43414E31 (transport header)

# EtherTypes
ET_IPV4 = 0x0800
ET_VLAN = 0x8100
ET_AVTP = 0x22f0
ET_PTP  = 0x88f7

# AVTP stream
AVTP_STREAM_ID = bytes.fromhex("00049f09698b0000")  # talker MAC + 0x0000
AVTP_RATE_HZ   = 1000                                 # benign stream frame rate

# gPTP
PTP_DOMAIN   = 0
PTP_CLOCK_ID = bytes.fromhex("00049ffffe09698b")      # grandmaster clockIdentity (EUI-64 of end0 MAC)
PTP_SYNC_HZ  = 8                                       # benign Sync rate

# benign periodic CAN-over-UDP messages
CAN_PERIODIC = [                # (can_id, period_ms, 8-byte data)
    (0x100, 10,  bytes.fromhex("1100000000000000")),
    (0x110, 10,  bytes.fromhex("1200000000000000")),
    (0x200, 20,  bytes.fromhex("2000000000000000")),
    (0x3ff, 50,  bytes.fromhex("3f00000000000000")),
]
CAN_DOS_ID = 0x000              # high-priority (lowest) ID used by the DoS attack

# ---- label tag (2-byte trailer, excluded from model features) ----
TAG_NORMAL = 0x0000
TAG = {"M_F": 0x4d46, "F_I": 0x4649, "P_I": 0x5049, "C_D": 0x4344, "C_R": 0x4352}
TAG_CODE = {v: k for k, v in TAG.items()}
TAG_LEN = 2

# ---- intensity levels (1 = stealthy ... 4 = blatant) ----
LEVELS = {
    "M_F": {1: dict(new_mac_per_s=50),   2: dict(new_mac_per_s=200),
            3: dict(new_mac_per_s=1000),  4: dict(new_mac_per_s=5000)},
    "F_I": {1: dict(inject_ratio=0.01),  2: dict(inject_ratio=0.10),
            3: dict(inject_ratio=0.50),   4: dict(inject_ratio=1.00)},   # relative to the benign stream rate
    "P_I": {1: dict(offset_ns=100),      2: dict(offset_ns=1000),
            3: dict(offset_ns=10000),     4: dict(offset_ns=100000)},    # correctionField offset
    "C_D": {1: dict(rate_mult=2),        2: dict(rate_mult=5),
            3: dict(rate_mult=10),        4: dict(rate_mult=50)},        # relative to the benign CAN rate
    "C_R": {1: dict(burst_ms=100, period_ms=1000), 2: dict(burst_ms=100, period_ms=500),
            3: dict(burst_ms=200, period_ms=250),   4: dict(burst_ms=0,  period_ms=0)},  # 0 = continuous
}

# total benign CAN message rate (sum of 1/period of the periodic IDs)
CAN_BASE_RATE_HZ = sum(1000.0 / p for (_, p, _) in CAN_PERIODIC)
