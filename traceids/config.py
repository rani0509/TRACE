"""Constants shared by all modules, and cache loading (no scapy dependency)."""
import os

import numpy as np

WIN = 50      # frames per window
STRIDE = 25   # frames between window starts
LMAX = 256    # payload bytes kept per window (AutoGuard / TOW-IDS input)

ATTACKS = ["C_D", "C_R", "F_I", "P_I", "M_F"]
ATTACK_NAMES = {"C_D": "CAN DoS", "C_R": "CAN Replay", "F_I": "AVTP Frame Injection",
                "P_I": "gPTP Injection", "M_F": "MAC Flooding"}

COMMON_FEATURE_NAMES = [
    "n_msgs", "n_unique_ids", "id_entropy", "max_id_share", "unseen_id_ratio",
    "iat_mean", "iat_std", "iat_min", "msgs_per_sec",
    "payload_byte_entropy", "payload_mean", "payload_std", "zero_byte_ratio", "ff_byte_ratio",
]
ETH_FEATURE_NAMES = [
    # Layer-2 protocol mix (8)
    "n_ethertypes", "ethertype_entropy", "nonbase_etype_ratio", "ptp_ratio",
    "avtp_ratio", "mrp_ratio", "vlan_switch_ratio", "rare_etype_ratio",
    # header diversity and protocol fields (11)
    "src_mac_div", "src_mac_ent", "dst_mac_div", "src_ip_div", "dst_ip_div",
    "port_ent", "port_div", "avtp_seq_gap", "avtp_stream_ent", "ptp_corr_var", "ptp_type_ent",
]


def load(cache_dir, name):
    """Cache file -> dict: Xcom, Xeth, Xpay, Xaero, pos (Ethernet windows) or X, y (CAN windows)."""
    d = np.load(os.path.join(cache_dir, f"{name}.npz"))
    return {k: d[k] for k in d.files}
