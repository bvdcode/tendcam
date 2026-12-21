"""G.711 audio for a shared TC camera session."""

import asyncio
import logging
import secrets
import struct
import time
from collections.abc import Callable

from .frames import RtpRecord
from .media import MediaTransport, TendUdpTimeout
from .playout import AudioFrame, AudioPlayout
from .protocol import TendCamera, TendStreamError
from .signaling import CxsConnection, TendSignalingTimeout, request_audio

_LOGGER = logging.getLogger(__name__)
_OPEN = 7
_DATA = 9
_FRAME_BYTES = 160
_FRAME_SECONDS = 0.020
_MAX_FRAMES = 15
_VOICE_IDLE_SECONDS = 1.0
_RECEIVE_TIMEOUT = 30.0
_RETRY_DELAY = 5.0
type AudioSink = Callable[[AudioFrame], None]


class Talkback:
    """Pace short G.711 frames and open the speaker only on microphone input."""

    def __init__(self, transport: MediaTransport) -> None:
        self._transport = transport
        self._pending = bytearray()
        self._index = 0
        self._sequence = 0
        self._base = secrets.randbits(31)
        self._started = str(time.time_ns() // 1_000_000).encode()
        self._timer: asyncio.TimerHandle | None = None

    def write(self, samples: bytes) -> None:
        """Bound latency if the microphone sends a burst of packets."""
        self._pending.extend(samples)
        if len(self._pending) > _MAX_FRAMES * _FRAME_BYTES:
            del self._pending[: -(_MAX_FRAMES * _FRAME_BYTES)]
        if self._timer is None and len(self._pending) >= _FRAME_BYTES:
            self._tick(asyncio.get_running_loop().time())

    def _tick(self, deadline: float) -> None:
        self._timer = None
        if self._index < 6:
            kind, sequence = (_OPEN, 1) if self._index % 2 == 0 else (_DATA, 0)
            frame = b""
        elif len(self._pending) >= _FRAME_BYTES:
            kind, sequence = _DATA, self._sequence
            self._sequence += 1
            frame = bytes(self._pending[:_FRAME_BYTES])
            del self._pending[:_FRAME_BYTES]
        else:
            return
        self._transport.send_talkback(self._packet(kind, sequence, frame))
        self._index += 1
        loop = asyncio.get_running_loop()
        now = loop.time()
        if now - deadline > _FRAME_SECONDS / 2:
            deadline = now
        next_tick = deadline + _FRAME_SECONDS
        self._timer = loop.call_at(next_tick, self._tick, next_tick)

    def _packet(self, kind: int, sequence: int, frame: bytes) -> bytes:
        destination = self._transport.camera.destination.encode()
        timestamp = (self._base + self._index * _FRAME_BYTES) & 0xFFFFFFFF
        body = (
            bytes([len(self._started)])
            + self._started
            + struct.pack("<II", sequence, len(frame))
            + frame
        )
        if kind == _DATA:
            body += bytes(4)
        return (
            struct.pack("<IHH", self._index, 1, 0)
            + struct.pack(">BBHII", 0x80, 8, self._index & 0xFFFF, timestamp, self._transport.ssrc)
            + struct.pack("<4sBBBHH", b"SDNK", 1, kind, 1, 0, len(destination))
            + destination
            + struct.pack("<I", len(body))
            + body
        )

    def close(self) -> None:
        """Discard buffered speech immediately when its source leaves."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._pending.clear()


class TendAudio:
    """Negotiate audio independently of video for all active listeners."""

    def __init__(self, connection: CxsConnection, camera: TendCamera, *, lan_only: bool) -> None:
        self._connection = connection
        self._camera = camera
        self._lan_only = lan_only
        self._listeners: set[AudioSink] = set()
        self._playout = AudioPlayout(self._broadcast)
        self._task: asyncio.Task[None] | None = None
        self._retry_at: float | None = None
        self._retry_used = False
        self._transport: MediaTransport | None = None
        self._speaker: AudioSink | None = None
        self._talkback: Talkback | None = None
        self._last_voice = 0.0
        self._session_ms = 0
        self._last_audio: float | None = None
        self._closed = False

    def subscribe(self, sink: AudioSink) -> None:
        """Start audio without blocking playback or delaying the first video frame."""
        if self._closed or sink in self._listeners:
            return
        self._listeners.add(sink)
        if self._task is None or (self._task.done() and self._retry_at is not None):
            self._start()

    def _start(self) -> None:
        self._task = asyncio.create_task(self._run())
        self._task.add_done_callback(self._finished)

    def unsubscribe(self, sink: AudioSink) -> None:
        """Stop the audio path as soon as the last audio viewer leaves."""
        self._listeners.discard(sink)
        if sink == self._speaker:
            self._stop_voice()
        if not self._listeners and self._task is not None:
            if self._task.done():
                self._task = None
            elif not self._task.cancelling():
                self._task.cancel()

    def _finished(self, task: asyncio.Task[None]) -> None:
        if self._task is task and (task.cancelling() or not self._listeners):
            self._task = None
            if self._listeners and not self._closed:
                self._start()

    def _receive(self, record: RtpRecord | None) -> None:
        if record is None:
            self._playout.reset()
            self._last_audio = None
            self._stop_voice()
            return
        self._playout.receive(record)

    def _broadcast(self, frame: AudioFrame) -> None:
        if self._last_audio is None:
            self._retry_used = False
            _LOGGER.debug("TC camera is sending G.711 audio")
        self._last_audio = time.monotonic()
        for sink in tuple(self._listeners):
            sink(frame)

    def speak(self, sink: AudioSink, samples: bytes) -> None:
        """Keep a single microphone active until it stops sending packets."""
        transport = self._transport
        if self._last_audio is None or sink not in self._listeners or transport is None:
            return
        now = time.monotonic()
        if now - self._last_audio >= _RECEIVE_TIMEOUT:
            self._stop_voice()
            return
        if self._speaker is not None and now - self._last_voice >= _VOICE_IDLE_SECONDS:
            self._stop_voice()
        if self._speaker is not None and self._speaker != sink:
            return
        if self._speaker is None:
            self._speaker = sink
            self._talkback = Talkback(transport)
            _LOGGER.debug("TC camera microphone input started over %s", transport.media_path)
        self._last_voice = now
        if self._talkback is not None:
            self._talkback.write(samples)

    def _stop_voice(self) -> None:
        if self._talkback is not None:
            self._talkback.close()
            self._talkback = None
        self._speaker = None

    async def _run(self) -> None:
        self._retry_used = False
        while self._listeners and not self._closed:
            if self._retry_at is not None:
                await asyncio.sleep(max(0.0, self._retry_at - time.monotonic()))
                self._retry_at = None
            try:
                await self._run_session()
                return
            except (OSError, ValueError, TendStreamError) as error:
                _LOGGER.debug("TC camera audio unavailable: %s", type(error).__name__)
                if not isinstance(error, (OSError, TendUdpTimeout, TendSignalingTimeout)):
                    return
                self._retry_at = time.monotonic() + _RETRY_DELAY
                if self._retry_used:
                    return
                self._retry_used = True

    async def _wait_for_audio_timeout(self) -> None:
        started = time.monotonic()
        while True:
            last = started if self._last_audio is None else self._last_audio
            remaining = last + _RECEIVE_TIMEOUT - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("TC camera stopped sending audio")
            await asyncio.sleep(remaining)

    async def _run_session(self) -> None:
        camera = self._camera
        self._session_ms = max(time.time_ns() // 1_000_000, self._session_ms + 1)
        session_id = f"{camera.device_id}:{self._session_ms}"
        offer = await request_audio(self._connection, camera, session_id)
        try:
            transport = MediaTransport(
                camera, offer, self._receive, audio=True, lan_only=self._lan_only
            )
            self._transport = transport
            await transport.punch()
            await self._connection.command(
                f"start-audio-receive|{camera.device_id}|{session_id}|9|",
                camera.destination,
                offer.correlation,
            )
            await self._wait_for_audio_timeout()
        finally:
            self._receive(None)
            if self._transport is not None:
                self._transport.close()
                self._transport = None
            try:
                async with asyncio.timeout(1):
                    await self._connection.command(
                        f"stop-audio-receive|{camera.device_id}|{session_id}|9|",
                        camera.destination,
                        offer.correlation,
                    )
            except (OSError, ValueError, TendStreamError) as error:
                _LOGGER.debug("TC camera audio stop failed: %s", type(error).__name__)

    async def close(self) -> None:
        """Finish stopping audio before closing the shared signaling connection."""
        self._closed = True
        self._stop_voice()
        self._listeners.clear()
        if self._task is not None:
            if not self._task.cancelling():
                self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
