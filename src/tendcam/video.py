"""H.264 picture timing, keyframe previews and delivery to local viewers."""

import asyncio
import logging
import time
from collections.abc import Callable, Set

from .packets import VideoFrame
from .rtp import VIDEO_CLOCK_RATE
from .viewer import Viewer

_LOGGER = logging.getLogger(__name__)
FRAME_TIMEOUT = 30
_MAX_SNAPSHOT_BYTES = 3_000_000


class VideoFeed:
    """Share one picture clock and decoder parameters across video consumers."""

    def __init__(
        self,
        viewers: Set[Viewer],
        on_snapshot: Callable[[bytes], None] | None,
        on_first_frame: Callable[[float], None],
    ) -> None:
        self._viewers = viewers
        self._on_snapshot = on_snapshot
        self._on_first_frame = on_first_frame
        self.snapshot: bytes | None = None
        self.first_frame_seconds: float | None = None
        self._started_at: float | None = None
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._picture_timestamp: int | None = None
        self._frame_deadline = 0.0
        self._keyframe_deadline = 0.0

    def set_snapshot_handler(self, handler: Callable[[bytes], None] | None) -> None:
        """Discard the saved frame when preview capture is disabled."""
        self._on_snapshot = handler
        if handler is None:
            self.snapshot = None

    def begin(self) -> None:
        """Include camera preparation in the time to the first decodable frame."""
        self._started_at = time.monotonic()
        self.first_frame_seconds = None

    @property
    def waiting_for_keyframe(self) -> bool:
        """Return whether the first decodable picture is still outstanding."""
        return self._started_at is not None

    def start_deadline(self) -> float:
        """Allow one full frame interval after the camera session opens."""
        self._frame_deadline = self._keyframe_deadline = (
            asyncio.get_running_loop().time() + FRAME_TIMEOUT
        )
        return self._frame_deadline

    def deadline(self, *, joining: bool) -> float:
        """Allow audio-only viewers to continue without a video keyframe."""
        if not joining and self._viewers and not any(v.video for v in self._viewers):
            return asyncio.get_running_loop().time() + FRAME_TIMEOUT
        if (joining or self._viewers) and not any(
            v.ready and not v.closed.is_set() for v in self._viewers
        ):
            return self._keyframe_deadline
        return self._frame_deadline

    def reset(self) -> None:
        """Forget decoder state while retaining the last preview."""
        self._sps = self._pps = None
        self._picture_timestamp = None

    def feed(self, frame: bytes, units: tuple[tuple[int, bytes], ...]) -> None:
        """Timestamp each picture once before distributing it to viewers."""
        types = {kind for kind, _ in units}
        for kind, nal in units:
            if kind == 7:
                self._sps = nal
            elif kind == 8:
                self._pps = nal
        keyframe = 5 in types and self._sps is not None and self._pps is not None
        if keyframe and self._started_at is not None:
            self.first_frame_seconds = round(time.monotonic() - self._started_at, 3)
            self._started_at = None
            self._on_first_frame(self.first_frame_seconds)
        video = self._stamp_picture(units)
        if keyframe:
            self._keyframe_deadline = self._frame_deadline
            self._capture_snapshot(frame, types)
        for viewer in self._viewers:
            viewer.feed(video, types, sps=self._sps, pps=self._pps)

    def _stamp_picture(self, units: tuple[tuple[int, bytes], ...]) -> VideoFrame:
        if self._picture_timestamp is None:
            ticks = time.monotonic_ns() * VIDEO_CLOCK_RATE // 1_000_000_000
            self._picture_timestamp = ticks & 0xFFFFFFFF
        video = VideoFrame(self._picture_timestamp, units)
        if video.ends_picture:
            self._picture_timestamp = None
            if self.first_frame_seconds is not None:
                self._frame_deadline = asyncio.get_running_loop().time() + FRAME_TIMEOUT
        return video

    def _capture_snapshot(self, frame: bytes, types: set[int]) -> None:
        if self._on_snapshot is None or not self._sps or not self._pps:
            return
        snapshot = (
            (self._sps if 7 not in types else b"") + (self._pps if 8 not in types else b"") + frame
        )
        if len(snapshot) <= _MAX_SNAPSHOT_BYTES:
            self.snapshot = snapshot
            try:
                self._on_snapshot(snapshot)
            except Exception as error:
                _LOGGER.debug("Camera preview callback failed: %s", type(error).__name__)
