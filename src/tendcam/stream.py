"""Share one camera session between local HTTP and RTSP viewers."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic

from aiohttp import web

from .http_video import HttpVideoServer
from .packets import VideoFrame, nals
from .protocol import CameraTargetSupplier, TendCameraTarget, TendStreamError
from .rtp import VIDEO_CLOCK_RATE
from .rtsp import RtspClient, RtspServer
from .session import TendSession
from .signaling import TendConfig
from .viewer import Viewer

_LOGGER = logging.getLogger(__name__)
_IDLE_SECONDS = 60
_FRAME_TIMEOUT = 30
_PREPARATION_RETRY_DELAY = 30.0
_OPEN_TIMEOUT = 60.0


class TendSourceError(TendStreamError):
    """A camera or credential supplier failed before the stream could open."""

    def __init__(self, cause: Exception, *, retry_after: float | None = None) -> None:
        super().__init__(type(cause).__name__)
        self.retry_after = retry_after


def _error_category(error: Exception) -> str:
    return str(error) if isinstance(error, TendSourceError) else type(error).__name__


async def _finish_cleanup(task: asyncio.Task[None]) -> None:
    cancellation = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as error:
            cancellation = error
    task.result()
    if cancellation is not None:
        raise cancellation


@dataclass(slots=True)
class _Playback:
    """Follow a single player's current preload preference and activity."""

    preload_enabled: Callable[[], bool] | None = None
    active: Callable[[], bool] | None = None

    @property
    def preloading(self) -> bool:
        return self.preload_enabled is not None and self.preload_enabled()


@dataclass(slots=True)
class _Opening:
    """One camera startup shared by every reader waiting for the session."""

    task: asyncio.Task[None]
    waiters: int = 0
    rtsp_retry_until: float = 0.0
    rtsp_retry: asyncio.Event | None = None

    async def cancel(self) -> None:
        """Finish releasing the transport before starting another session."""
        if not self.task.cancelling():
            self.task.cancel()
        await asyncio.wait((self.task,))


class TendLiveStream:
    """Expose one TC camera session to multiple local stream consumers."""

    def __init__(
        self,
        target_supplier: CameraTargetSupplier,
        token_supplier: Callable[[], Awaitable[str]],
        *,
        config: TendConfig,
        idle_seconds: float | None = None,
        on_snapshot: Callable[[bytes], None] | None = None,
        on_diagnostic: Callable[[str, str | int | float | None], None] | None = None,
        prepare_on_disconnect: bool = False,
        lan_only: bool = False,
        fallback_target_supplier: CameraTargetSupplier | None = None,
    ) -> None:
        self._config = config
        self._idle_seconds = idle_seconds
        self._on_snapshot = on_snapshot
        self._snapshot_frame: bytes | None = None
        self._on_diagnostic = on_diagnostic
        self._last_media_path = "unknown"
        self._first_frame_started: float | None = None
        self._first_frame_seconds: float | None = None
        self._target_supplier = target_supplier
        self._target_task: asyncio.Future[TendCameraTarget] | None = None
        self._preparation_error: str | None = None
        self._preparation_retry_at = 0.0
        self._prepare_on_disconnect = prepare_on_disconnect
        self._fallback_target_supplier = fallback_target_supplier
        self._lan_only = lan_only
        self._token_supplier = token_supplier
        self._http = HttpVideoServer(self._handle_http)
        self._rtsp = RtspServer(self._handle_rtsp, self._can_play)
        self._server_lock = asyncio.Lock()
        self._session_lock = asyncio.Lock()
        self._playbacks: dict[bool, _Playback] = {}
        self._reconnect_until = 0.0
        self._reconnect_sources: set[bool] = set()
        self._fast_retry_used = False
        self._opening: _Opening | None = None
        self._session: TendSession | None = None
        self._frame_timer: asyncio.TimerHandle | None = None
        self._frame_deadline = 0.0
        self._keyframe_deadline = 0.0
        self._viewers: set[Viewer] = set()
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._picture_timestamp: int | None = None
        self._idle_timer: asyncio.TimerHandle | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._shutdown_task: asyncio.Task[None] | None = None
        self._closed = False

    def update_camera_settings(
        self,
        *,
        idle_seconds: float | None,
        prepare_on_disconnect: bool,
        on_snapshot: Callable[[bytes], None] | None,
        on_diagnostic: Callable[[str, str | int | float | None], None] | None,
    ) -> None:
        """Apply new camera metadata without replacing the local playback URLs."""
        previous_timeout = self._idle_timeout
        self._idle_seconds = idle_seconds
        self._prepare_on_disconnect = prepare_on_disconnect
        self._on_snapshot = on_snapshot
        if on_snapshot is None:
            self._snapshot_frame = None
        diagnostics_enabled = self._on_diagnostic is None and on_diagnostic is not None
        self._on_diagnostic = on_diagnostic

        opening = self._opening
        if opening is not None and not prepare_on_disconnect:
            opening.rtsp_retry_until = 0.0
        if self._idle_timer is not None:
            deadline = self._idle_timer.when() + min(0.0, self._idle_timeout - previous_timeout)
            if opening is not None and opening.rtsp_retry is not None:
                deadline = min(deadline, opening.rtsp_retry_until)
            self._cancel_idle_close()
            self._idle_timer = asyncio.get_running_loop().call_at(deadline, self._start_idle_close)

        if diagnostics_enabled and (
            (
                opening is not None
                and not opening.task.done()
                and self._first_frame_started is not None
            )
            or (self._session is not None and not self._session.ended)
        ):
            self._report("start")
            self._last_media_path = "unknown"
            self._report_media_path()
            if self._first_frame_seconds is not None:
                self._report("first_frame", self._first_frame_seconds)
            self._report("consumers", len(self._viewers))

    @property
    def snapshot_frame(self) -> bytes | None:
        """Return the last complete frame retained for a preview-enabled camera."""
        return self._snapshot_frame

    async def source_url(self, *, audio: bool = False) -> str:
        """Start only the requested loopback source, without opening the camera."""
        async with self._server_lock:
            if self._closed:
                raise TendStreamError("Camera stream is closed")
            server = self._rtsp if audio else self._http
            return await server.url()

    async def close_source(self, *, audio: bool) -> None:
        """Retire one local source while the other remains available."""
        cleanup = asyncio.Task(
            self._close_source(audio=audio), loop=asyncio.get_running_loop(), eager_start=True
        )
        await _finish_cleanup(cleanup)

    async def _close_source(self, *, audio: bool) -> None:
        async with self._server_lock:
            self._playbacks.pop(audio, None)
            server = self._rtsp if audio else self._http
            await server.close()
            async with self._session_lock:
                self._reconnect_sources.discard(audio)
                if not self._reconnect_sources:
                    self._reconnect_until = 0.0
                if audio and self._opening is not None:
                    self._opening.rtsp_retry_until = 0.0
                await self._release_startup()

    def _report(self, event: str, value: str | int | float | None = None) -> None:
        if self._on_diagnostic is not None:
            try:
                self._on_diagnostic(event, value)
            except Exception as error:
                _LOGGER.debug("Camera diagnostic callback failed: %s", type(error).__name__)

    async def _subscribe(self, *, video: bool = True, rtsp: bool = False) -> Viewer:
        opening = await self._session_opening(video=video, rtsp=rtsp)
        if opening is not None:
            await self._join_opening(opening, rtsp=rtsp)
        if self._closed or self._session is None or self._session.ended:
            raise TendStreamError("Camera stream is closed")
        self._cancel_idle_close()
        self._report_media_path()
        viewer = Viewer(video=video, rtsp=rtsp)
        self._viewers.add(viewer)
        self._report("consumers", len(self._viewers))
        return viewer

    @property
    def _preloading(self) -> bool:
        return any(player.preloading for player in self._playbacks.values())

    @property
    def _in_use(self) -> bool:
        """A playback consumer can outlive its current reader connection."""
        return any(p.active is not None and p.active() for p in self._playbacks.values())

    async def _join_opening(self, opening: _Opening, *, rtsp: bool = False) -> None:
        opening.waiters += 1
        try:
            await asyncio.shield(opening.task)
        finally:
            opening.waiters -= 1
            if not opening.task.done():
                if rtsp and self._prepare_on_disconnect:
                    opening.rtsp_retry_until = (
                        asyncio.get_running_loop().time() + self._idle_timeout
                    )
                async with self._session_lock:
                    if self._opening is opening:
                        await self._release_startup()

    async def _release_startup(self) -> None:
        opening = self._opening
        if opening is not None and opening.waiters:
            return
        if self._reconnect_sources or self._preloading or self._in_use:
            return
        if opening is None:
            await self._cancel_preparation()
            return
        loop = asyncio.get_running_loop()
        if opening.rtsp_retry_until <= loop.time():
            await opening.cancel()
            await self._cancel_preparation()
        elif opening.rtsp_retry is None:
            opening.rtsp_retry = asyncio.Event()
            self._cancel_idle_close()
            self._idle_timer = loop.call_at(opening.rtsp_retry_until, self._start_idle_close)

    async def _session_opening(self, *, video: bool, rtsp: bool) -> _Opening | None:
        async with self._session_lock:
            if self._opening is not None and self._opening.task.cancelling():
                await asyncio.wait((self._opening.task,))
            if self._closed:
                raise TendStreamError("Camera stream is closed")
            if self._opening is not None:
                if self._reconnect_sources:
                    self._reconnect_sources.add(rtsp)
                if self._opening.rtsp_retry is not None:
                    self._cancel_idle_close()
                    self._opening.rtsp_retry.set()
                    self._opening.rtsp_retry = None
                return self._opening
            if self._session is not None:
                if video:
                    self._check_frames(self._session, joining=True)
                if not self._session.ended:
                    return None
            self._cancel_idle_close()
            await self._close_session()
            if bool(self._closed):
                raise TendStreamError("Camera stream is closed")
            reconnecting = monotonic() < self._reconnect_until
            if reconnecting:
                self._reconnect_sources.add(rtsp)
            else:
                self._reconnect_sources.clear()
            task = asyncio.create_task(self._start_session(reconnecting=reconnecting))
            self._opening = _Opening(task)
            task.add_done_callback(self._opening_finished)
            return self._opening

    def _opening_finished(self, task: asyncio.Task[None]) -> None:
        self._opening = None
        if task.cancelled():
            self._cancel_idle_close()
            return
        if (error := task.exception()) is not None:
            self._cancel_idle_close()
            _LOGGER.debug("Camera startup failed: %s", type(error).__name__)
            return
        self._reconnect_until = 0.0
        self._reconnect_sources.clear()
        if self._idle_timer is None:
            self._schedule_idle_close()

    async def _start_session(self, *, reconnecting: bool) -> None:
        self._last_media_path = "unknown"
        self._first_frame_started = time.monotonic()
        self._first_frame_seconds = None
        self._report("start")
        try:
            async with asyncio.timeout(_OPEN_TIMEOUT):
                await self._open_session()
        except asyncio.CancelledError:
            self._report("end")
            raise
        except (TendStreamError, OSError, ValueError) as error:
            self._report("error", _error_category(error))
            if self._preparation_error is None:
                self._pause_preparation(error)
            if reconnecting:
                self._reconnect_until = self._preparation_retry_at + self._idle_timeout
            if isinstance(error, ValueError):
                raise TendStreamError("Invalid camera session data") from error
            raise

    async def _wait_for_reader(self) -> None:
        while self._opening is not None and self._opening.rtsp_retry is not None:
            await self._opening.rtsp_retry.wait()
        if self._closed:
            raise TendStreamError("Camera stream is closed")

    async def _open_session(self) -> None:
        await self._wait_for_reader()
        target = await self._prepare_target()
        await self._wait_for_reader()
        token = await self._token_supplier()
        await self._wait_for_reader()
        self._session = await TendSession.open(
            target,
            token,
            self._on_frame,
            config=self._config,
            lan_only=self._lan_only,
            fallback_target_supplier=self._fallback_target_supplier,
        )
        loop = asyncio.get_running_loop()
        self._frame_deadline = loop.time() + _FRAME_TIMEOUT
        self._keyframe_deadline = self._frame_deadline
        self._frame_timer = loop.call_at(self._frame_deadline, self._check_frames, self._session)

    def _check_frames(self, session: TendSession, *, joining: bool = False) -> None:
        if self._session is not session or self._closed or session.ended:
            return
        if self._frame_timer is not None:
            self._frame_timer.cancel()
        loop = asyncio.get_running_loop()
        if not joining and self._viewers and not any(v.video for v in self._viewers):
            self._frame_timer = loop.call_later(_FRAME_TIMEOUT, self._check_frames, session)
            return
        deadline = self._frame_deadline
        if (joining or self._viewers) and not any(
            v.ready and not v.closed.is_set() for v in self._viewers
        ):
            deadline = self._keyframe_deadline
        if loop.time() < deadline:
            self._frame_timer = loop.call_at(deadline, self._check_frames, session)
            return
        session.ended = True
        self._end_video(stalled=True)
        self._schedule_idle_close()

    def _pause_preparation(self, error: TendStreamError | OSError | ValueError) -> str:
        reason = _error_category(error)
        retry_delay = _PREPARATION_RETRY_DELAY
        if isinstance(error, TendSourceError) and error.retry_after is not None:
            reason += f" (retry after {error.retry_after:.0f}s)"
            retry_delay = max(retry_delay, error.retry_after)
        return self._set_preparation_error(reason, retry_delay)

    def _set_preparation_error(self, reason: str, retry_delay: float) -> str:
        self._preparation_error = f"Camera could not prepare for live video: {reason}"
        self._preparation_retry_at = monotonic() + retry_delay
        return self._preparation_error

    def _can_play(self) -> bool:
        return self._preparation_error is None or monotonic() >= self._preparation_retry_at

    async def _prepare_target(self) -> TendCameraTarget:
        if not self._can_play():
            raise TendStreamError(self._preparation_error)
        self._preparation_error = None
        self._preparation_retry_at = 0.0
        if self._target_task is None:
            self._target_task = asyncio.ensure_future(self._target_supplier())
        try:
            return await self._target_task
        except (TendSourceError, OSError) as error:
            raise TendStreamError(self._pause_preparation(error)) from None
        finally:
            self._target_task = None

    def _end_video(self, *, stalled: bool = False) -> None:
        if not self._closed and self._session is not None:
            self._report("error", "VideoEnded")
            if self._session.ended and self._frame_timer is not None:
                self._frame_timer.cancel()
                self._frame_timer = None
                self._schedule_reconnect(stalled=stalled)
        for viewer in self._viewers:
            viewer.end()

    def _schedule_reconnect(self, *, stalled: bool) -> None:
        self._reconnect_sources = {viewer.rtsp for viewer in self._viewers}
        if self._fast_retry_used:
            self._set_preparation_error("VideoEnded", _PREPARATION_RETRY_DELAY)
            if self._viewers or stalled:
                self._reconnect_until = self._preparation_retry_at + self._idle_timeout
            return
        if not stalled and not self._viewers:
            self._fast_retry_used = self._first_frame_started is not None
            return
        self._fast_retry_used = True
        self._reconnect_until = monotonic() + self._idle_timeout
        if self._viewers and self._prepare_on_disconnect and self._target_task is None:
            self._target_task = asyncio.ensure_future(self._target_supplier())

    async def _cancel_preparation(self) -> None:
        if self._target_task is not None:
            target_task, self._target_task = self._target_task, None
            target_task.cancel()
            await asyncio.gather(target_task, return_exceptions=True)

    def _report_media_path(self) -> None:
        if self._on_diagnostic is not None and self._session is not None:
            path = self._session.media_path
            if path != self._last_media_path:
                self._last_media_path = path
                self._report("transport", path)

    def _stamp_picture(self, units: tuple[tuple[int, bytes], ...]) -> VideoFrame:
        if self._picture_timestamp is None:
            ticks = time.monotonic_ns() * VIDEO_CLOCK_RATE // 1_000_000_000
            self._picture_timestamp = ticks & 0xFFFFFFFF
        video = VideoFrame(self._picture_timestamp, units)
        if video.ends_picture:
            self._picture_timestamp = None
            if self._frame_timer is not None and self._first_frame_started is None:
                self._frame_deadline = asyncio.get_running_loop().time() + _FRAME_TIMEOUT
        return video

    def _on_frame(self, frame: bytes) -> None:
        if not frame:
            self._end_video()
            return
        if self._session is not None and self._session.ended:
            return
        units = nals(frame)
        types = {kind for kind, _ in units}
        if not types:
            return
        self._report_media_path()
        for kind, nal in units:
            if kind == 7:
                self._sps = nal
            elif kind == 8:
                self._pps = nal
        keyframe = 5 in types and self._sps is not None and self._pps is not None
        if keyframe and self._first_frame_started is not None:
            self._first_frame_seconds = round(time.monotonic() - self._first_frame_started, 3)
            self._report("first_frame", self._first_frame_seconds)
            self._first_frame_started = None
            self._fast_retry_used = False
        video = self._stamp_picture(units)
        if keyframe:
            self._keyframe_deadline = self._frame_deadline
        self._capture_snapshot(frame, types)
        for viewer in self._viewers:
            viewer.feed(video, types, sps=self._sps, pps=self._pps)

    def _capture_snapshot(self, frame: bytes, types: set[int]) -> None:
        if self._on_snapshot is None or 5 not in types or not self._sps or not self._pps:
            return
        snapshot = (
            (self._sps if 7 not in types else b"") + (self._pps if 8 not in types else b"") + frame
        )
        if len(snapshot) <= 3_000_000:
            self._snapshot_frame = snapshot
            try:
                self._on_snapshot(snapshot)
            except Exception as error:
                _LOGGER.debug("Camera preview callback failed: %s", type(error).__name__)

    async def _handle_http(self, request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            headers={"Content-Type": "video/h264", "Cache-Control": "no-store"}
        )

        async def send(frame: VideoFrame) -> None:
            await response.write(b"".join(unit for _, unit in frame.units))

        try:
            viewer = await self._subscribe()
        except (OSError, TendStreamError) as error:
            _LOGGER.warning("TC camera live video unavailable: %s", _error_category(error))
            raise web.HTTPServiceUnavailable() from error
        try:
            await response.prepare(request)
            await viewer.write_to(send, stall_limit=_FRAME_TIMEOUT)
        except (ConnectionError, TimeoutError):
            _LOGGER.debug("Local HTTP video reader disconnected")
        finally:
            self._unsubscribe(viewer)
        return response

    async def _handle_rtsp(self, client: RtspClient) -> None:
        viewer: Viewer | None = None
        try:
            viewer = await self._subscribe(video=client.wants_video, rtsp=True)
            assert self._session is not None
            client.start(self._session.audio)
            if not viewer.video:
                await viewer.closed.wait()
                return
            await viewer.write_to(client.send_video, stall_limit=_FRAME_TIMEOUT)
        except (OSError, TendStreamError, ValueError) as error:
            if viewer is not None and isinstance(error, OSError):
                return
            _LOGGER.warning(
                "TC camera live video unavailable: %s",
                str(error) if isinstance(error, TendStreamError) else type(error).__name__,
            )
            if viewer is None:
                client.unavailable()
        finally:
            if viewer is not None:
                self._unsubscribe(viewer)

    async def prepare_for_playback(
        self,
        *,
        audio: bool = False,
        preload_enabled: Callable[[], bool] | None = None,
        playback_active: Callable[[], bool] | None = None,
    ) -> bool:
        """Start preloading in the background or await an on-demand session."""
        player = self._playbacks.setdefault(audio, _Playback())
        player.preload_enabled = preload_enabled
        player.active = playback_active
        try:
            if player.preloading and not self._can_play():
                return not self._closed
            opening = await self._session_opening(video=True, rtsp=audio)
            if opening is None:
                self._schedule_idle_close()
            elif not player.preloading:
                await self._join_opening(opening)
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if not self._closed or caller is None or caller.cancelling():
                raise
            return False
        except (TendStreamError, OSError):
            if self._closed or self._playbacks.get(audio) is not player:
                return False
            raise
        return not self._closed and self._playbacks.get(audio) is player

    def _unsubscribe(self, viewer: Viewer) -> None:
        self._viewers.discard(viewer)
        self._report("consumers", len(self._viewers))
        if viewer.ready and self._session is not None and self._viewers:
            self._check_frames(self._session)
        self._schedule_idle_close()

    @property
    def _idle_timeout(self) -> float:
        return _IDLE_SECONDS if self._idle_seconds is None else self._idle_seconds

    def _schedule_idle_close(self) -> None:
        if self._viewers or self._closed:
            return
        delay = self._idle_timeout
        if self._session is not None and self._session.ended and self._target_task is None:
            delay = 0
        self._cancel_idle_close()
        self._idle_timer = asyncio.get_running_loop().call_later(delay, self._start_idle_close)

    def _cancel_idle_close(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _start_idle_close(self) -> None:
        self._idle_timer = None
        self._idle_task = asyncio.create_task(self._close_if_idle())

    async def _close_if_idle(self) -> None:
        async with self._session_lock:
            if self._viewers:
                return
            if self._opening is not None:
                if self._opening.rtsp_retry is not None:
                    await self._opening.cancel()
                return
            if self._session is not None and self._session.ended:
                await self._close_session()
            if self._in_use and (self._session is not None or self._target_task is not None):
                self._schedule_idle_close()
                return
            await self._cancel_preparation()
            await self._close_session()

    async def _close_session(self) -> None:
        if self._frame_timer is not None:
            self._frame_timer.cancel()
            self._frame_timer = None
        if self._session is not None:
            await self._session.close()
            self._session = None
            self._report("end")
        self._sps = self._pps = None
        self._picture_timestamp = None

    async def close(self) -> None:
        """Close the stream before propagating cancellation."""
        if self._shutdown_task is None:
            self._closed = True
            if self._target_task is not None:
                self._target_task.cancel()
            self._shutdown_task = asyncio.create_task(self._shutdown())
        await _finish_cleanup(self._shutdown_task)

    async def _shutdown(self) -> None:
        self._cancel_idle_close()
        self._on_frame(b"")
        try:
            async with self._server_lock:
                self._playbacks.clear()
                try:
                    await self._rtsp.close()
                finally:
                    await self._http.close()
        finally:
            if self._opening is not None:
                await self._opening.cancel()
            await self._cancel_preparation()
            if self._idle_task is not None:
                await self._idle_task
            async with self._session_lock:
                await self._close_session()
