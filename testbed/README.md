# Hardware testbed: environment, collection code and data

This folder contains the zonal in-vehicle network testbed used for the testbed evaluation
(Table 9): a description of the setup, the traffic and attack generators that produced the
capture, and the capture itself.

## Setup

```
NXP i.MX 8M Plus (EVN) ── port 1 ┐
                                 ├─ TP-Link TL-SG105E ── port 2 ── PC (capture, port mirroring)
NXP S32K344 (IVN, lwIP) ─ port 3 ┘
```

| Device | Role |
|---|---|
| NXP i.MX 8M Plus | Zonal/central node. Generates the benign traffic and, as a compromised node, injects the attacks (raw L2 frames; can spoof MAC addresses, AVTP stream IDs and CAN IDs, but cannot modify firmware or break cryptography). |
| NXP S32K344 | Zone ECU running lwIP; receives the CAN-over-UDP messages. No firmware change is needed for collection. |
| TP-Link TL-SG105E | Managed switch; mirrors all ports to the capture PC. |
| PC | Captures the mirrored traffic (`tcpdump -i <mirror_if> -w session.pcap`). |

## Benign traffic (`collection/gen_normal.py`)

| Stream | Content | Rate |
|---|---|---|
| AVTP (0x22F0) | AAF stream, talker MAC → 91:e0:f0:00:00:01 | 1,000 frames/s |
| gPTP (0x88F7) | Sync + Follow_Up from the grandmaster (i.MX) | 8 pairs/s |
| CAN-over-UDP (IPv4) | IDs 0x100 and 0x110 (10 ms), 0x200 (20 ms), 0x3FF (50 ms), i.MX → S32K344 | 270 messages/s |

## Attacks (`collection/attacks/`)

All attacks reuse legitimate identifiers (masquerading), so they stay inside the benign protocol
space. Each attack has four intensity levels (1 = stealthy, 4 = blatant).

| Code | Attack | Masquerade | Level 1 / 2 / 3 / 4 |
|---|---|---|---|
| M_F | MAC flooding | random source MACs within the legitimate OUI 00:04:9f, ordinary IPv4/UDP frames | 50 / 200 / 1,000 / 5,000 new MACs/s |
| F_I | AVTP frame injection | legitimate stream ID and talker MAC; forged payload, duplicated/rewound sequence numbers | 1 / 10 / 50 / 100 % of the stream rate |
| P_I | gPTP manipulation | grandmaster MAC and clockIdentity; offset in the Follow_Up correctionField | ±100 ns / ±1 µs / ±10 µs / ±100 µs |
| C_D | CAN DoS | legitimate CAN-over-UDP transport, high-priority CAN ID 0x000, talker MAC | 2 / 5 / 10 / 50 × the benign CAN rate |
| C_R | CAN replay | benign CAN-over-UDP frames replayed unchanged | 100 ms bursts every 1 s / every 500 ms, 200 ms every 250 ms / continuous |

## Labels

Every frame sent by the generators ends with a 2-byte tag: `0x0000` benign, `0x4D46` (MF),
`0x4649` (FI), `0x5049` (PI), `0x4344` (CD), `0x4352` (CR). AVTP frames are padded from 50 to 60
bytes, so their tag sits at bytes 50–51. The tag gives labels that do not depend on clock
alignment; `traceids/data_testbed.py` reads it and strips it before computing features, so the
models never see it. Frames without a tag (switch and host background traffic: RRCP, ARP, IPv6,
LLDP) are benign.

## Session (`collection/run_collection.sh`)

60 s of benign traffic, then 20 attack segments (5 attacks × levels 1–4, in the order M_F, F_I,
P_I, C_D, C_R), each 20 s long and followed by 10 s of benign traffic. The benign generator runs
during the whole session.

## Data: `data/testbed_session.pcap.gz`

| Property | Value |
|---|---|
| Format | classic pcap, Ethernet, microsecond timestamps, gzip-compressed (Wireshark opens it directly) |
| Duration / frames | 689 s / 1,291,526 frames |
| Frames per class | benign 875,339 (+2,750 untagged background), M_F 125,000, F_I 32,200, P_I 1,280, C_D 209,597, C_R 45,360 |
| Windows (50 frames, stride 25) | benign 19,633, C_D 12,523, C_R 4,257, F_I 4,782, P_I 1,316, M_F 9,149 |
| SHA-256 (decompressed pcap) | `fc59d24121b18fb0b79ffdcadb4e0030ba88fdc8ec0b0f3c202637409ff175e0` |

```bash
python prepare_testbed.py --pcap testbed/data/testbed_session.pcap.gz     # feature caches
python run_compare.py --dataset testbed --seeds 0 30                     # Table 9
```

## Collecting a new session

1. Set the MAC/IP addresses in `collection/config.py` to your devices
   (`collection/tools/sniff.py` lists the senders seen on the interface).
2. Copy `collection/` to the i.MX (standard Python 3 only, no packages needed).
3. Start the capture on the PC, then on the i.MX run `bash run_collection.sh`
   (root is needed for raw sockets; set `IFACE=<interface>` if it is not `end0`).
