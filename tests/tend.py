"""Synthetic camera datagrams for the Tend transport tests."""

import ipaddress
import struct
from ssl import PROTOCOL_TLS_CLIENT, SSLContext

from tendcam import TendConfig
from tendcam.protocol import _sdnk

TEND_CONFIG = TendConfig(partner_id="test", ssl_context=SSLContext(PROTOCOL_TLS_CLIENT))

SPS = b"\x00\x00\x00\x01\x67s"
PPS = b"\x00\x00\x00\x01\x68p"
IDR = b"\x00\x00\x00\x01\x65i"
PFRAME = b"\x00\x00\x00\x01\x61p"


def candidates(*peers: tuple[str, int]) -> bytes:
    """Build a broker announcement with up to four UDP endpoints."""
    data = bytearray(_sdnk(2, bytes(90)))
    for offset, (host, port) in zip(range(20, 108, 22), peers, strict=False):
        data[offset : offset + 4] = ipaddress.IPv4Address(host).packed
        struct.pack_into(">H", data, offset + 20, port)
    return bytes(data)


def audio_packet(number: int) -> bytes:
    """Build a single G.711 record with a recognizable sample value."""
    samples = bytes([number & 255]) * 160
    record = struct.pack("<II", len(samples) + 4, number) + samples
    body = b"\x02\x00\x00\x00" + record
    payload = b"wa" + struct.pack("<I", len(body)) + body
    rtp = struct.pack(">BBHII", 0x80, 8, number & 0xFFFF, number * 160 & 0xFFFFFFFF, 17)
    return struct.pack("<II", number, 1) + rtp + payload
