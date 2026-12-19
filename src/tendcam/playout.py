"""Order shared G.711 audio before distributing it to RTSP viewers."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from .frames import RtpRecord
from .rtp import RTP_SEQUENCE_MODULUS

_REORDER_SECONDS = 0.040
_MAX_PENDING = 8
_TIMESTAMP_MODULUS = 1 << 32


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """PCMU samples and the missing samples preceding them."""

    samples: bytes
    skipped_samples: int = 0


@dataclass(frozen=True, slots=True)
class _PendingPacket:
    record: RtpRecord
    deadline: float


class AudioPlayout:
    """Deliver contiguous audio immediately and wait briefly for missing packets."""

    def __init__(self, emit: Callable[[AudioFrame], None]) -> None:
        self._emit = emit
        self._ssrc: int | None = None
        self._next_sequence = 0
        self._next_timestamp = 0
        self._pending: dict[int, _PendingPacket] = {}
        self._timer: asyncio.TimerHandle | None = None

    def reset(self) -> None:
        """Discard delayed audio when its source changes or closes."""
        self._cancel_timer()
        self._pending.clear()
        self._ssrc = None

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _distance(self, sequence: int) -> int:
        return (sequence - self._next_sequence) % RTP_SEQUENCE_MODULUS

    def receive(self, record: RtpRecord) -> None:
        """Ignore late packets and hold each out-of-order sequence at most once."""
        if self._ssrc != record.ssrc:
            self.reset()
            self._ssrc = record.ssrc
            self._next_sequence = record.sequence
            self._next_timestamp = record.timestamp

        distance = self._distance(record.sequence)
        if distance >= RTP_SEQUENCE_MODULUS // 2 or record.sequence in self._pending:
            return
        if distance:
            deadline = asyncio.get_running_loop().time() + _REORDER_SECONDS
            self._pending[record.sequence] = _PendingPacket(record, deadline)
            if self._timer is not None and len(self._pending) < _MAX_PENDING:
                return
        else:
            self._play(record)
        self._drain()

    def _drain(self) -> None:
        self._cancel_timer()
        while self._pending:
            sequence = self._next_sequence
            if sequence not in self._pending:
                loop = asyncio.get_running_loop()
                deadline = min(packet.deadline for packet in self._pending.values())
                if len(self._pending) < _MAX_PENDING and loop.time() < deadline:
                    self._timer = loop.call_at(deadline, self._drain)
                    return
                sequence = min(self._pending, key=self._distance)
            self._play(self._pending.pop(sequence).record)

    def _play(self, record: RtpRecord) -> None:
        gap = (record.timestamp - self._next_timestamp) % _TIMESTAMP_MODULUS
        if gap >= _TIMESTAMP_MODULUS // 2:
            gap = 0
        self._next_sequence = (record.sequence + 1) % RTP_SEQUENCE_MODULUS
        self._next_timestamp = (record.timestamp + len(record.data)) % _TIMESTAMP_MODULUS
        self._emit(AudioFrame(record.data, gap))
