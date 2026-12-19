"""Reassemble Tend media fragments and decode their records."""

import struct
from collections.abc import Callable
from dataclasses import dataclass

from .protocol import decode_audio_payload, decode_video_payload, media_payload_size

_RTP_HEADER_SIZE = 12


@dataclass(frozen=True, slots=True)
class RtpRecord:
    """Decoded camera data and the timing of its source packet."""

    sequence: int
    timestamp: int
    ssrc: int
    data: bytes


class TendFrameAssembler:
    """Own the pending RTP fragments and emit complete media records."""

    def __init__(
        self,
        aes_key: str,
        on_frame: Callable[[RtpRecord], None],
        on_rtp: Callable[[bytes], None],
        *,
        audio: bool = False,
    ) -> None:
        self._aes_key = aes_key
        self._audio = audio
        self._decode = decode_audio_payload if audio else decode_video_payload
        self._on_frame = on_frame
        self._on_rtp = on_rtp
        self._frame_number: int | None = None
        self._packet = bytearray()
        self._last_datagram: bytes | None = None

    def reset(self) -> None:
        """Discard fragments when the negotiated source changes."""
        self._frame_number = None
        self._packet.clear()
        self._last_datagram = None

    def receive(self, data: bytes) -> None:
        """Emit audio as soon as complete and video at the next packet boundary."""
        if len(data) < 8 or data == self._last_datagram:
            return
        self._last_datagram = data
        frame_number = struct.unpack_from("<I", data)[0]
        if frame_number != self._frame_number:
            if not self._audio:
                self._flush_rtp()
            self._packet.clear()
            self._frame_number = frame_number
        self._packet.extend(data[8:])
        if not self._audio:
            return
        size = media_payload_size(self._packet, _RTP_HEADER_SIZE)
        if size is None or len(self._packet) < _RTP_HEADER_SIZE + size:
            return
        if len(self._packet) == _RTP_HEADER_SIZE + size:
            self._flush_rtp()
        self._packet.clear()

    def _flush_rtp(self) -> None:
        if len(self._packet) < _RTP_HEADER_SIZE or self._packet[0] >> 6 != 2:
            return
        rtp = bytes(self._packet)
        records = self._decode(rtp[_RTP_HEADER_SIZE:], self._aes_key)
        if self._audio and not records:
            return
        self._on_rtp(rtp)
        sequence, timestamp, ssrc = struct.unpack_from(">HII", rtp, 2)
        for record in records:
            self._on_frame(RtpRecord(sequence, timestamp, ssrc, record))
