"""Share a camera session through an aiohttp loopback video source."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from time import monotonic

from aiohttp import ClientError, web

from .protocol import CameraTargetSupplier, TendCameraTarget, TendStreamError
from .session import TendSession
from .signaling import TendConfig

_LOGGER = logging.getLogger(__name__)
_IDLE_SECONDS = 60
_FRAME_TIMEOUT = 30
_SHUTDOWN_TIMEOUT = 0.1
_PREPARATION_RETRY_DELAY = 30.0


class TendSourceError(TendStreamError):
    """A target or token supplier failed, optionally with a retry delay in seconds."""

    def __init__(self, cause: Exception, *, retry_after: float | None = None) -> None:
        super().__init__(type(cause).__name__)
        self.retry_after = retry_after


def _error_category(error: Exception) -> str:
    return str(error) if isinstance(error, TendSourceError) else type(error).__name__


def _nals(data: bytes) -> list[tuple[int, bytes]]:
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
    return units


class _Viewer:
    def __init__(self) -> None:
        self.frames: asyncio.Queue[bytes] = asyncio.Queue(maxsize=60)
        self.ready = False
        self.ended = False

    def put(self, frame: bytes) -> None:
        if self.ended:
            return
        if self.frames.full():
            self.frames.get_nowait()
        self.frames.put_nowait(frame)

    def end(self) -> None:
        self.put(b"")
        self.ended = True

    def feed(self, frame: bytes, types: set[int], *, sps: bytes | None, pps: bytes | None) -> None:
        """Start a consumer at a keyframe with the current decoder parameters."""
        if not self.ready:
            if 5 not in types or sps is None or pps is None:
                return
            if 7 not in types:
                self.put(sps)
            if 8 not in types:
                self.put(pps)
            self.ready = True
        self.put(frame)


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
        self._target_supplier = target_supplier
        self._target_task: asyncio.Future[TendCameraTarget] | None = None
        self._preparation_error: str | None = None
        self._preparation_retry_at = 0.0
        self._prepare_on_disconnect = prepare_on_disconnect
        self._fallback_target_supplier = fallback_target_supplier
        self._lan_only = lan_only
        self._token_supplier = token_supplier
        self._runner: web.AppRunner | None = None
        self._url: str | None = None
        self._server_lock = asyncio.Lock()
        self._session_lock = asyncio.Lock()
        self._session: TendSession | None = None
        self._viewers: set[_Viewer] = set()
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._idle_timer: asyncio.TimerHandle | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._shutdown_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def snapshot_frame(self) -> bytes | None:
        """Return the last complete frame retained for a preview-enabled camera."""
        return self._snapshot_frame

    async def source_url(self) -> str:
        """Start a loopback-only server with an unguessable stream path."""
        async with self._server_lock:
            if self._closed:
                raise TendStreamError("Camera stream is closed")
            if self._url is None:
                path = "/" + secrets.token_urlsafe(24) + ".h264"
                app = web.Application()
                app.router.add_get(path, self._handle_client)
                runner = web.AppRunner(
                    app,
                    access_log=None,
                    handler_cancellation=True,
                    shutdown_timeout=_SHUTDOWN_TIMEOUT,
                )
                try:
                    await runner.setup()
                    site = web.TCPSite(runner, "127.0.0.1", 0)
                    await site.start()
                    self._url = f"{site.name}{path}"
                    self._runner = runner
                finally:
                    if self._url is None:
                        await runner.cleanup()
            return self._url

    def _report(self, event: str, value: str | int | float | None = None) -> None:
        if self._on_diagnostic is not None:
            try:
                self._on_diagnostic(event, value)
            except Exception as error:
                _LOGGER.debug("Camera diagnostic callback failed: %s", type(error).__name__)

    async def _subscribe(self) -> _Viewer:
        async with self._session_lock:
            if self._closed:
                raise TendStreamError("Camera stream is closed")
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            if self._session is None or self._session.ended:
                await self._close_session()
                if bool(self._closed):
                    raise TendStreamError("Camera stream is closed")
                self._last_media_path = "unknown"
                self._first_frame_started = time.monotonic()
                self._report("start")
                try:
                    target = await self._prepare_target()
                    if bool(self._closed):
                        raise TendStreamError("Camera stream is closed")
                    token = await self._token_supplier()
                    if bool(self._closed):
                        raise TendStreamError("Camera stream is closed")
                    self._session = await TendSession.open(
                        target,
                        token,
                        self._on_frame,
                        config=self._config,
                        lan_only=self._lan_only,
                        fallback_target_supplier=self._fallback_target_supplier,
                    )
                    if bool(self._closed):
                        await self._close_session()
                        raise TendStreamError("Camera stream is closed")
                except asyncio.CancelledError:
                    self._report("end")
                    raise
                except Exception as error:
                    self._report("error", _error_category(error))
                    raise
            self._report_media_path()
            viewer = _Viewer()
            self._viewers.add(viewer)
            self._report("consumers", len(self._viewers))
            return viewer

    async def _prepare_target(self) -> TendCameraTarget:
        if self._preparation_error is not None and monotonic() < self._preparation_retry_at:
            raise TendStreamError(self._preparation_error)
        if self._target_task is None:
            self._target_task = asyncio.ensure_future(self._target_supplier())
        try:
            target = await self._target_task
        except (ClientError, OSError, TendSourceError) as error:
            reason = _error_category(error)
            retry_delay = _PREPARATION_RETRY_DELAY
            if isinstance(error, TendSourceError) and error.retry_after is not None:
                reason += f" (retry after {error.retry_after:.0f}s)"
                retry_delay = max(retry_delay, error.retry_after)
            self._preparation_error = f"Camera could not prepare for live video: {reason}"
            self._preparation_retry_at = monotonic() + retry_delay
            raise TendStreamError(self._preparation_error) from None
        else:
            self._preparation_error = None
            self._preparation_retry_at = 0.0
            return target
        finally:
            self._target_task = None

    def _prepare_after_disconnect(self) -> None:
        if (
            self._prepare_on_disconnect
            and self._viewers
            and self._session is not None
            and self._session.ended
            and self._target_task is None
        ):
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

    def _on_frame(self, frame: bytes) -> None:
        if not frame:
            if not self._closed and self._session is not None:
                self._report("error", "VideoEnded")
                self._prepare_after_disconnect()
            for viewer in self._viewers:
                viewer.end()
            return
        units = _nals(frame)
        types = {kind for kind, _ in units}
        if not types:
            return
        self._report_media_path()
        for kind, nal in units:
            if kind == 7:
                self._sps = nal
            elif kind == 8:
                self._pps = nal
        if 5 in types and self._sps and self._pps and self._first_frame_started is not None:
            self._report("first_frame", round(time.monotonic() - self._first_frame_started, 3))
            self._first_frame_started = None
        self._capture_snapshot(frame, types)
        for viewer in self._viewers:
            viewer.feed(frame, types, sps=self._sps, pps=self._pps)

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

    async def _handle_client(self, request: web.Request) -> web.StreamResponse:
        viewer: _Viewer | None = None
        response = web.StreamResponse(
            headers={"Content-Type": "video/h264", "Cache-Control": "no-store"}
        )
        try:
            viewer = await self._subscribe()
            await response.prepare(request)
            while True:
                try:
                    async with asyncio.timeout(_FRAME_TIMEOUT):
                        frame = await viewer.frames.get()
                except TimeoutError as error:
                    if self._session is not None:
                        self._session.ended = True
                    self._on_frame(b"")
                    raise TendStreamError("Camera stopped sending video") from error
                if not frame:
                    break
                async with asyncio.timeout(_FRAME_TIMEOUT):
                    await response.write(frame)
        except (ConnectionError, TimeoutError) as error:
            _LOGGER.debug("Tend stream consumer disconnected: %s", type(error).__name__)
            if not response.prepared:
                raise web.HTTPServiceUnavailable() from error
        except (ClientError, OSError, TendStreamError, ValueError) as error:
            _LOGGER.warning(
                "TC camera live video unavailable: %s",
                str(error) if isinstance(error, TendStreamError) else type(error).__name__,
            )
            if not response.prepared:
                raise web.HTTPServiceUnavailable() from error
        finally:
            if viewer is not None:
                self._unsubscribe(viewer)
        return response

    async def prepare_for_playback(self) -> None:
        """Prepare the camera before starting a media reader with a short timeout."""
        viewer = await self._subscribe()
        self._unsubscribe(viewer)

    def _unsubscribe(self, viewer: _Viewer) -> None:
        self._viewers.discard(viewer)
        self._report("consumers", len(self._viewers))
        if not self._viewers and not self._closed:
            delay = _IDLE_SECONDS if self._idle_seconds is None else self._idle_seconds
            if self._session is not None and self._session.ended and self._target_task is None:
                delay = 0
            self._idle_timer = asyncio.get_running_loop().call_later(delay, self._start_idle_close)

    def _start_idle_close(self) -> None:
        self._idle_timer = None
        self._idle_task = asyncio.create_task(self._close_if_idle())

    async def _close_if_idle(self) -> None:
        async with self._session_lock:
            if not self._viewers:
                await self._cancel_preparation()
                await self._close_session()

    async def _close_session(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
            self._report("end")
        self._sps = self._pps = None

    async def close(self) -> None:
        """Finish cleanup even when the caller cancels entity removal."""
        if self._shutdown_task is None:
            self._closed = True
            if self._target_task is not None:
                self._target_task.cancel()
            self._shutdown_task = asyncio.create_task(self._shutdown())
        try:
            await asyncio.shield(self._shutdown_task)
        except asyncio.CancelledError:
            await self._shutdown_task
            raise

    async def _shutdown(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
        self._on_frame(b"")
        try:
            async with self._server_lock:
                if self._runner is not None:
                    await self._runner.cleanup()
                    self._runner = None
        finally:
            await self._cancel_preparation()
            if self._idle_task is not None:
                await self._idle_task
            async with self._session_lock:
                await self._close_session()
