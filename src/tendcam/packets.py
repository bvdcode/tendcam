"""RTP packetization for the local H.264 and G.711 tracks."""

import secrets
import struct
from collections.abc import Iterator
from dataclasses import dataclass

_MAX_PAYLOAD = 1400


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """Annex B units sharing one presentation time across all viewers."""

    timestamp: int
    units: tuple[tuple[int, bytes], ...]

    @property
    def ends_picture(self) -> bool:
        """Parameter sets and supplemental information precede the picture."""
        return any(kind in (1, 5) for kind, _ in self.units)


def nals(data: bytes) -> tuple[tuple[int, bytes], ...]:
    """Split Annex B video into typed units, retaining the start codes."""
    starts: list[tuple[int, int]] = []
    index = data.find(b"\x00\x00\x01")
    while index != -1:
        starts.append((index - 1, 4) if index and data[index - 1] == 0 else (index, 3))
        index = data.find(b"\x00\x00\x01", index + 3)
    units: list[tuple[int, bytes]] = []
    for position, (start, prefix) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(data)
        if end > start + prefix:
            units.append((data[start + prefix] & 0x1F, data[start:end]))
    return tuple(units)


def microphone_samples(packet: bytes) -> bytes:
    """Strip the RTP header, extension and padding from an 8 kHz PCMU packet."""
    if len(packet) < 12 or packet[0] >> 6 != 2 or packet[1] & 0x7F:
        return b""
    start = 12 + (packet[0] & 15) * 4
    if packet[0] & 0x10:
        if start + 4 > len(packet):
            return b""
        start += 4 + struct.unpack_from(">H", packet, start + 2)[0] * 4
    end = len(packet)
    if packet[0] & 0x20:
        if not packet[-1]:
            return b""
        end -= packet[-1]
    return packet[start:end] if end > start else b""


class RtpTrack:
    """Encode interleaved RTP for one negotiated TCP channel."""

    def __init__(self, channel: int) -> None:
        self._channel = channel
        self._sequence = secrets.randbits(16)
        self._ssrc = secrets.randbits(32)
        self._timestamp = secrets.randbits(32)

    def _encode(self, payload: bytes, payload_type: int) -> bytes:
        header = struct.pack(
            ">BBHBBHII",
            36,
            self._channel,
            12 + len(payload),
            0x80,
            payload_type,
            self._sequence,
            self._timestamp,
            self._ssrc,
        )
        self._sequence = (self._sequence + 1) & 0xFFFF
        return header + payload

    def advance_audio(self, sample_count: int) -> None:
        """Advance the PCMU clock even when a viewer drops samples."""
        self._timestamp = (self._timestamp + sample_count) & 0xFFFFFFFF

    def audio(self, samples: bytes) -> Iterator[bytes]:
        """Use the sample count as the PCMU clock."""
        for index in range(0, len(samples), _MAX_PAYLOAD):
            chunk = samples[index : index + _MAX_PAYLOAD]
            packet = self._encode(chunk, 0)
            self.advance_audio(len(chunk))
            yield packet

    def video(self, frame: VideoFrame) -> Iterator[bytes]:
        """Packetize Annex B access units as single NALs or RFC 6184 FU-A fragments."""
        self._timestamp = frame.timestamp
        for index, (kind, unit) in enumerate(frame.units):
            nal = unit[4:] if unit.startswith(b"\x00\x00\x00\x01") else unit[3:]
            marker = 0x80 if index == len(frame.units) - 1 and frame.ends_picture else 0
            if len(nal) <= _MAX_PAYLOAD:
                yield self._encode(nal, 96 | marker)
                continue
            for offset in range(1, len(nal), _MAX_PAYLOAD - 2):
                chunk = nal[offset : offset + _MAX_PAYLOAD - 2]
                last = offset + len(chunk) == len(nal)
                flags = (0x80 if offset == 1 else 0) | (0x40 if last else 0)
                header = bytes(((nal[0] & 0xE0) | 28, kind | flags))
                yield self._encode(header + chunk, 96 | (marker if last else 0))
