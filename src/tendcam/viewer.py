"""Bounded per-reader playback of shared camera frames."""

import asyncio
from collections.abc import Awaitable, Callable

from .packets import VideoFrame


class Viewer:
    """Buffer live frames independently for one HTTP or RTSP reader."""

    def __init__(self, *, video: bool = True, rtsp: bool = False) -> None:
        self.video = video
        self.rtsp = rtsp
        self.frames: asyncio.Queue[VideoFrame | None] = asyncio.Queue(maxsize=60)
        self.ready = False
        self.closed = asyncio.Event()

    def put(self, frame: VideoFrame | None) -> None:
        """Drop the oldest pending frame when this reader falls behind."""
        if self.closed.is_set():
            return
        if self.frames.full():
            self.frames.get_nowait()
        self.frames.put_nowait(frame)

    def end(self) -> None:
        """Wake readers and prevent further writes."""
        if self.video:
            self.put(None)
        self.closed.set()

    async def write_to(
        self, send: Callable[[VideoFrame], Awaitable[None]], *, stall_limit: float
    ) -> None:
        """Bound both frame waits and writes to a slow reader."""
        while True:
            async with asyncio.timeout(stall_limit):
                frame = await self.frames.get()
            if frame is None:
                return
            async with asyncio.timeout(stall_limit):
                await send(frame)

    def feed(
        self, frame: VideoFrame, types: set[int], *, sps: bytes | None, pps: bytes | None
    ) -> None:
        """Start a consumer at a keyframe with the current decoder parameters."""
        if not self.video:
            return
        if not self.ready:
            if 5 not in types or sps is None or pps is None:
                return
            if 7 not in types:
                self.put(VideoFrame(frame.timestamp, ((7, sps),)))
            if 8 not in types:
                self.put(VideoFrame(frame.timestamp, ((8, pps),)))
            self.ready = True
        self.put(frame)
