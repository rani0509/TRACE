"""Build the testbed feature caches from a tagged session capture (run once).

python prepare_testbed.py --pcap <session.pcap>
"""
import argparse

from traceids import data_testbed

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pcap", required=True)
ap.add_argument("--cache", default="cache/testbed")
a = ap.parse_args()
data_testbed.prepare(a.pcap, a.cache)
