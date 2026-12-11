#!/usr/bin/env bash
# Collection run (on the i.MX). The PC captures the whole run through port mirroring.
#   bash run_collection.sh
# Order: 60 s benign baseline, then every (attack x level) segment injected on top of the
# benign traffic. Labels come from the frame tags; seg_log.csv is only for cross-checking.

set -u
cd "$(dirname "$0")"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

IFACE="${IFACE:-end0}"   # interface on switch port 1; otherwise: IFACE=eth1 bash run_collection.sh
echo "[run] iface=$IFACE  (devices: $(ls /sys/class/net | tr '\n' ' '))"

# Give the interface an address in the S32K subnet (must match TALKER_IP in config.py).
$SUDO ip addr add 192.168.0.100/24 dev "$IFACE" 2>/dev/null || true

BASELINE=60        # benign only (s)
SEG=20             # attack segment length (s)
GAP=10             # benign gap between segments (s)
LEVELS="1 2 3 4"
ATTACKS="mac_flooding avtp_injection gptp_sync can_dos can_replay"

# total duration (the benign generator runs for the whole session)
NSEG=0; for A in $ATTACKS; do for L in $LEVELS; do NSEG=$((NSEG+1)); done; done
TOTAL=$(( BASELINE + NSEG*(SEG+GAP) + 20 ))
echo "[run] total ${TOTAL}s, ${NSEG} segments"

echo "seg,attack,level,start_epoch,end_epoch" > seg_log.csv

# benign generator in the background
$SUDO python3 gen_normal.py --seconds "$TOTAL" --iface "$IFACE" &
GENPID=$!
echo "[run] gen_normal pid=$GENPID, baseline ${BASELINE}s..."
sleep "$BASELINE"

SEGI=0
for A in $ATTACKS; do
  for L in $LEVELS; do
    SEGI=$((SEGI+1))
    S=$(date +%s)
    echo "[run] seg$SEGI  $A level$L  (${SEG}s)"
    $SUDO python3 attacks/$A.py --level "$L" --seconds "$SEG" --iface "$IFACE"
    E=$(date +%s)
    echo "$SEGI,$A,$L,$S,$E" >> seg_log.csv
    sleep "$GAP"
  done
done

wait $GENPID 2>/dev/null
echo "[run] done."
