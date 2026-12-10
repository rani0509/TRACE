"""Build the public feature caches (run once).

python prepare_public.py --pcap <TOW-IDS test pcap> --labels <y_test.csv> --can <gear_dataset.csv>
"""
import argparse

from traceids import data_public

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pcap", required=True, help="Automotive_Ethernet_with_Attack_original_10_17_20_04_test.pcap")
ap.add_argument("--labels", required=True, help="y_test.csv of the same capture")
ap.add_argument("--can", required=True, help="HCRL Car-Hacking gear_dataset.csv (CAN pretraining)")
ap.add_argument("--cache", default="cache/public")
a = ap.parse_args()
data_public.prepare(a.pcap, a.labels, a.can, a.cache)
