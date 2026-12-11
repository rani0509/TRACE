"""Frame builders, 2-byte trailing tag, raw-socket sender and a minimal pcap reader.

Standard library only. Every transmitted frame ends with a 2-byte tag
(label only; the feature extractor removes it).
"""
import socket, struct, time, random

import config as C


# ---------- helpers ----------
def mac2b(mac):   return bytes(int(x, 16) for x in mac.split(":"))
def ip2b(ip):     return bytes(int(x) for x in ip.split("."))

def _cksum(data):
    if len(data) % 2: data += b"\x00"
    s = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    s = (s >> 16) + (s & 0xffff); s += (s >> 16)
    return (~s) & 0xffff


# ---------- L2/L3/L4 headers ----------
def eth_hdr(dst_mac, src_mac, ethertype):
    return mac2b(dst_mac) + mac2b(src_mac) + struct.pack("!H", ethertype)

def _ipv4_udp(src_ip, dst_ip, sport, dport, payload):
    udp_len = 8 + len(payload)
    udp = struct.pack("!HHHH", sport, dport, udp_len, 0) + payload
    pseudo = ip2b(src_ip) + ip2b(dst_ip) + struct.pack("!BBH", 0, 17, udp_len)
    csum = _cksum(pseudo + udp) or 0xffff
    udp = struct.pack("!HHHH", sport, dport, udp_len, csum) + payload
    total = 20 + udp_len
    ip = struct.pack("!BBHHHBBH", 0x45, 0, total, random.randint(0, 0xffff),
                     0x4000, 64, 17, 0) + ip2b(src_ip) + ip2b(dst_ip)
    ip = ip[:10] + struct.pack("!H", _cksum(ip)) + ip[12:]
    return ip + udp


# ---------- tag ----------
def _tag(b):   return struct.pack("!H", b)
def read_tag(frame):
    """Last 2 bytes -> label code ('M_F', ...), 'NORMAL' or 'UNTAGGED'."""
    if len(frame) < C.TAG_LEN: return "UNTAGGED"
    t = struct.unpack("!H", frame[-C.TAG_LEN:])[0]
    if t == C.TAG_NORMAL: return "NORMAL"
    return C.TAG_CODE.get(t, "UNTAGGED")


# ---------- frame builders (all tagged) ----------
def avtp_frame(seq, src_mac=C.TALKER_MAC, dst_mac=C.AVTP_MCAST,
               stream_id=C.AVTP_STREAM_ID, payload=b"\x00" * 16, tag=C.TAG_NORMAL):
    # minimal AAF AVTPDU header: subtype/sv/seq/stream_id/timestamp ...
    hdr = bytes([0x02, 0x81, (seq & 0xff), 0x00]) + stream_id + \
          struct.pack("!I", int(time.time() * 1e9) & 0xffffffff) + b"\x00" * 4
    body = hdr + payload
    # 50-byte frame + tag; Sender pads it to 60 bytes, so the tag sits at bytes 50-51
    return eth_hdr(dst_mac, src_mac, C.ET_AVTP) + body + _tag(tag)

def ptp_frame(msg_type, seq, correction_ns=0, origin_ns=None,
              src_mac=C.GM_MAC, dst_mac=C.PTP_MCAST, clock_id=C.PTP_CLOCK_ID,
              tag=C.TAG_NORMAL):
    if origin_ns is None: origin_ns = int(time.time() * 1e9)
    corr = int(correction_ns) << 16                      # correctionField = ns * 2^16
    b0 = (msg_type & 0x0f)                                # transportSpecific = 0
    hdr = struct.pack("!BBHBxH", b0, 0x02, 44, C.PTP_DOMAIN, 0)   # + flagField = 0
    hdr += struct.pack("!q", corr) + b"\x00" * 4                 # correctionField(8) + reserved(4)
    hdr += clock_id + struct.pack("!H", 1)                        # sourcePortIdentity(10)
    hdr += struct.pack("!HBb", seq & 0xffff, 0, 0)               # sequenceId + control + logInterval
    secs = origin_ns // 1_000_000_000; nsec = origin_ns % 1_000_000_000
    body = struct.pack("!HI", (secs >> 32) & 0xffff, secs & 0xffffffff) + struct.pack("!I", nsec)
    return eth_hdr(dst_mac, src_mac, C.ET_PTP) + hdr + body + _tag(tag)

def canudp_payload(can_id, data8, seq, resv=0):
    d = (data8 + b"\x00" * 8)[:8]
    return C.CANUDP_MAGIC + struct.pack("!IB", can_id & 0x7ff, len(d)) + d + \
           struct.pack("!IB", seq & 0xffffffff, resv & 0xff)

def canudp_frame(can_id, data8, seq, resv=0, src_mac=C.TALKER_MAC, dst_mac=C.LISTENER_MAC,
                 src_ip=C.TALKER_IP, dst_ip=C.LISTENER_IP, tag=C.TAG_NORMAL):
    udp = _ipv4_udp(src_ip, dst_ip, C.CANUDP_SPORT, C.CANUDP_DPORT,
                    canudp_payload(can_id, data8, seq, resv))
    return eth_hdr(dst_mac, src_mac, C.ET_IPV4) + udp + _tag(tag)

def junk_ipv4_frame(src_mac, dst_mac=C.LISTENER_MAC, tag=C.TAG_NORMAL, n=46):
    # MAC flooding: ordinary IPv4/UDP frame (no distinctive marker), only the source MAC changes
    udp = _ipv4_udp("169.254.99.9", "169.254.99.1", 40000, 40001, b"\x00" * n)
    return eth_hdr(dst_mac, src_mac, C.ET_IPV4) + udp + _tag(tag)


# ---------- transmission ----------
class Sender:
    def __init__(self, iface=C.IFACE):
        self.s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))
        self.s.bind((iface, 0))
    def send(self, frame):
        if len(frame) < 60: frame += b"\x00" * (60 - len(frame))   # minimum frame size
        self.s.send(frame)
    def close(self): self.s.close()


# ---------- call fn() at rate_hz for `seconds` ----------
def pace(rate_hz, seconds, fn):
    if rate_hz <= 0: return 0
    interval = 1.0 / rate_hz; n = 0
    t0 = time.perf_counter(); end = t0 + seconds; nxt = t0
    while time.perf_counter() < end:
        fn(); n += 1; nxt += interval
        sl = nxt - time.perf_counter()
        if sl > 0: time.sleep(sl)
        elif sl < -0.5: nxt = time.perf_counter()   # reset if far behind schedule
    return n


# ---------- minimal classic pcap reader ----------
def pcap_read(path):
    """yield (ts, frame); big/little endian, micro- or nanosecond timestamps; classic pcap only."""
    with open(path, "rb") as f:
        gh = f.read(24)
        magic = gh[:4]
        if magic == b"\xa1\xb2\xc3\xd4":   endo, res = "!", 1e6
        elif magic == b"\xd4\xc3\xb2\xa1": endo, res = "<", 1e6
        elif magic == b"\xa1\xb2\x3c\x4d": endo, res = "!", 1e9
        elif magic == b"\x4d\x3c\xb2\xa1": endo, res = "<", 1e9
        else: raise ValueError("unsupported format (pcapng?): convert to classic pcap")
        while True:
            ph = f.read(16)
            if len(ph) < 16: break
            sec, sub, incl, orig = struct.unpack(endo + "IIII", ph)
            data = f.read(incl)
            if len(data) < incl: break
            yield (sec + sub / res, data)
