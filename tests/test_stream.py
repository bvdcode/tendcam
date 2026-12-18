"""Exercise the local HTTP stream with real loopback connections."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import pytest
from aiohttp import ClientSession

from tendcam import TendCameraTarget, TendConfig, TendSourceError, TendStreamError
from tendcam.stream import TendLiveStream, _Viewer

SPS = b"\x00\x00\x00\x01\x67s"
PPS = b"\x00\x00\x00\x01\x68p"
IDR = b"\x00\x00\x00\x01\x65i"
PFRAME = b"\x00\x00\x00\x01\x61p"


@pytest.fixture
async def live(open_session: AsyncMock, config: TendConfig) -> AsyncGenerator[TendLiveStream, None]:
    del open_session
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=config,
    )
    try:
        yield stream
    finally:
        await asyncio.wait_for(stream.close(), 2)


@pytest.mark.parametrize("error_type", [OSError, asyncio.CancelledError])
async def test_failed_server_start_releases_runner_and_can_retry(
    live: TendLiveStream, error_type: type[OSError] | type[asyncio.CancelledError]
) -> None:
    with patch(
        "tendcam.stream.web.TCPSite.start",
        autospec=True,
        side_effect=error_type,
    ) as start:
        with pytest.raises(error_type):
            await live.source_url()
        assert start.call_args.args[0]._runner.server is None
        assert live._runner is None
    assert (await live.source_url()).startswith("http://127.0.0.1:")


async def test_consumers_share_session_and_disconnect_independently(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    url = await live.source_url()
    async with ClientSession() as client:
        first = await client.get(url)
        second = await client.get(url)
        assert first.status == second.status == 200
        assert len(live._viewers) == 2
        open_session.assert_awaited_once()
        live._on_frame(PFRAME)
        live._on_frame(SPS)
        live._on_frame(PPS)
        live._on_frame(IDR)
        expected = SPS + PPS + IDR
        assert await asyncio.wait_for(first.content.readexactly(len(expected)), 1) == expected
        assert await asyncio.wait_for(second.content.readexactly(len(expected)), 1) == expected
        first.close()
        for _ in range(100):
            if len(live._viewers) == 1:
                break
            await asyncio.sleep(0.001)
        assert len(live._viewers) == 1
        live._on_frame(PFRAME)
        assert await asyncio.wait_for(second.content.readexactly(len(PFRAME)), 1) == PFRAME
        open_session.return_value.close.assert_not_awaited()
        second.close()


async def test_idle_session_is_closed(live: TendLiveStream, open_session: AsyncMock) -> None:
    with patch.object(live, "_idle_seconds", 0.01):
        async with ClientSession() as client:
            response = await client.get(await live.source_url())
            response.close()
        for _ in range(100):
            if open_session.return_value.close.await_count:
                break
            await asyncio.sleep(0.005)
    open_session.return_value.close.assert_awaited_once()
    assert live._session is None


async def test_signaling_loss_allows_fresh_connection(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    async with ClientSession() as client:
        url = await live.source_url()
        response = await client.get(url)
        open_session.return_value.ended = True
        live._on_frame(b"")
        assert await asyncio.wait_for(response.read(), 1) == b""
        previous = open_session.return_value
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        response = await client.get(url)
        assert response.status == 200
        assert open_session.await_count == 2
        previous.close.assert_awaited_once()
        response.close()


async def test_no_frames_discards_stalled_session(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    with patch("tendcam.stream._FRAME_TIMEOUT", 0.01):
        async with ClientSession() as client:
            response = await client.get(await live.source_url())
            assert await asyncio.wait_for(response.read(), 1) == b""
            previous = open_session.return_value
            open_session.return_value = MagicMock(ended=False, close=AsyncMock())
            response = await client.get(await live.source_url())
            assert response.status == 200
            assert open_session.await_count == 2
            previous.close.assert_awaited_once()
            response.close()


async def test_failed_setup_returns_http_error(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    open_session.side_effect = TendStreamError("Camera unavailable")
    async with ClientSession() as client:
        response = await client.get(await live.source_url())
        assert response.status == 503
    assert not live._viewers


async def test_unknown_path_never_connects_camera(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    url = urlsplit(await live.source_url())
    assert url.hostname == "127.0.0.1"
    async with ClientSession() as client:
        response = await client.get(f"http://{url.netloc}/unknown")
        assert response.status == 404
    open_session.assert_not_awaited()


async def test_close_releases_nonreading_consumer(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    url = urlsplit(await live.source_url())
    reader, writer = await asyncio.open_connection(url.hostname, url.port, limit=1024)
    try:
        writer.write(f"GET {url.path} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
        await writer.drain()
        await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 1)
        live._on_frame(SPS)
        live._on_frame(PPS)
        for _ in range(60):
            live._on_frame(IDR + bytes(256 * 1024))
        await asyncio.sleep(0.1)
        await asyncio.wait_for(live.close(), 1)
        open_session.return_value.close.assert_awaited_once()
        assert not live._viewers
    finally:
        writer.transport.abort()
        with contextlib.suppress(ConnectionError):
            await writer.wait_closed()


async def test_close_cancels_hung_setup(live: TendLiveStream, open_session: AsyncMock) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang(*args: object, **kwargs: object) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    open_session.side_effect = hang
    url = urlsplit(await live.source_url())
    reader, writer = await asyncio.open_connection(url.hostname, url.port)
    writer.write(f"GET {url.path} HTTP/1.0\r\n\r\n".encode())
    await writer.drain()
    await asyncio.wait_for(started.wait(), 1)
    await asyncio.wait_for(live.close(), 1)
    assert cancelled.is_set()
    await asyncio.wait_for(reader.read(), 1)
    writer.close()
    await writer.wait_closed()


async def test_cancelled_close_finishes_cleanup(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def finish_close() -> None:
        started.set()
        await release.wait()

    open_session.return_value.close.side_effect = finish_close
    async with ClientSession() as client:
        await client.get(await live.source_url())
        task = asyncio.create_task(live.close())
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await live.close()
    assert live._session is None
    open_session.return_value.close.assert_awaited_once()


async def test_keyframe_cache_has_parameter_sets_and_does_not_subscribe(config: TendConfig) -> None:
    callback = MagicMock()
    token = AsyncMock()
    stream = TendLiveStream(
        AsyncMock(), token, config=config, idle_seconds=20, on_snapshot=callback
    )
    assert not stream.snapshot_frame
    stream._on_frame(IDR)
    stream._on_frame(SPS)
    stream._on_frame(PPS)
    stream._on_frame(PFRAME)
    assert not stream.snapshot_frame
    stream._on_frame(IDR)
    assert stream.snapshot_frame == SPS + PPS + IDR
    callback.assert_called_once_with(SPS + PPS + IDR)
    stream._on_frame(PFRAME)
    stream._on_frame(b"")
    assert stream.snapshot_frame == SPS + PPS + IDR
    token.assert_not_awaited()
    await stream.close()


def test_queue_end_survives_backpressure() -> None:
    viewer = _Viewer()
    for _ in range(viewer.frames.maxsize):
        viewer.put(b"frame")
    viewer.end()
    viewer.put(b"late")
    queued = [viewer.frames.get_nowait() for _ in range(viewer.frames.qsize())]
    assert queued[-1] == b""
    assert b"late" not in queued


async def test_prepare_runs_once_for_concurrent_consumers_and_again_for_reconnect(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def prepare() -> TendCameraTarget:
        entered.set()
        await release.wait()
        return TendCameraTarget(destination="alias:mac1")

    preparation = AsyncMock(side_effect=prepare)
    stream = TendLiveStream(preparation, AsyncMock(return_value="token"), config=config)
    try:
        first = asyncio.create_task(stream._subscribe())
        await entered.wait()
        second = asyncio.create_task(stream._subscribe())
        await asyncio.sleep(0)
        preparation.assert_awaited_once()
        open_session.assert_not_awaited()
        release.set()
        viewers = await asyncio.gather(first, second)
        assert len(set(viewers)) == 2
        preparation.assert_awaited_once()
        open_session.assert_awaited_once()
        assert stream._session is not None
        stream._session.ended = True
        await stream._subscribe()
        assert preparation.await_count == 2
        assert open_session.await_count == 2
    finally:
        await stream.close()


async def test_preparation_is_passive_until_a_consumer_subscribes(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    prepare = AsyncMock()
    token = AsyncMock(return_value="token")
    stream = TendLiveStream(prepare, token, config=config)
    try:
        assert (await stream.source_url()).startswith("http://127.0.0.1:")
        prepare.assert_not_awaited()
        token.assert_not_awaited()
        open_session.assert_not_awaited()
    finally:
        await stream.close()


async def test_close_cancels_pending_wake_before_token_or_camera_session(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return TendCameraTarget(destination="alias:mac1")

    token = AsyncMock(return_value="token")
    stream = TendLiveStream(prepare, token, config=config)
    subscribe = asyncio.create_task(stream._subscribe())
    await started.wait()
    await asyncio.wait_for(stream.close(), 1)
    with pytest.raises(asyncio.CancelledError):
        await subscribe
    assert stopped.is_set()
    assert stream._target_task is None
    token.assert_not_awaited()
    open_session.assert_not_awaited()


async def test_cancelled_subscriber_allows_next_consumer_to_prepare(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        await release.wait()
        return TendCameraTarget(destination="alias:mac1")

    preparation = AsyncMock(side_effect=prepare)
    stream = TendLiveStream(preparation, AsyncMock(return_value="token"), config=config)
    first = asyncio.create_task(stream._subscribe())
    await started.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert stream._target_task is None
    open_session.assert_not_awaited()
    try:
        release.set()
        await stream._subscribe()
        assert preparation.await_count == 2
        open_session.assert_awaited_once()
    finally:
        await stream.close()


async def test_failed_preparation_is_sanitized_and_does_not_open_video(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    token = AsyncMock(return_value="token")
    stream = TendLiveStream(
        AsyncMock(side_effect=TendSourceError(LookupError("private"))), token, config=config
    )
    try:
        with pytest.raises(TendStreamError, match="prepare for live video") as error:
            await stream._subscribe()
        assert "private" not in str(error.value)
        token.assert_not_awaited()
        open_session.assert_not_awaited()
    finally:
        await stream.close()


async def test_close_during_old_session_cleanup_prevents_reconnect_wake(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def cleanup() -> None:
        cleanup_started.set()
        await release_cleanup.wait()

    prepare = AsyncMock()
    token = AsyncMock(return_value="token")
    stream = TendLiveStream(prepare, token, config=config)
    stream._session = MagicMock(ended=True, close=AsyncMock(side_effect=cleanup))
    subscribe = asyncio.create_task(stream._subscribe())
    await cleanup_started.wait()
    closing = asyncio.create_task(stream.close())
    await asyncio.sleep(0)
    assert stream._closed
    release_cleanup.set()
    with pytest.raises(TendStreamError, match="closed"):
        await asyncio.wait_for(subscribe, 1)
    await asyncio.wait_for(closing, 1)
    prepare.assert_not_awaited()
    token.assert_not_awaited()
    open_session.assert_not_awaited()


async def test_diagnostic_callback_failure_preserves_media_and_idle_cleanup(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    def fail(event: str, value: object) -> None:
        raise RuntimeError("synthetic diagnostic failure")

    closed = asyncio.Event()
    open_session.return_value.close.side_effect = closed.set
    live._on_diagnostic = fail
    open_session.return_value.media_path = "lan"
    with patch("tendcam.stream._IDLE_SECONDS", 0):
        async with ClientSession() as client:
            response = await client.get(await live.source_url())
            live._on_frame(SPS + PPS + IDR)
            assert await response.content.readexactly(len(SPS + PPS + IDR)) == SPS + PPS + IDR
            response.close()
        await asyncio.wait_for(closed.wait(), 1)
    open_session.return_value.close.assert_awaited_once()


async def test_lan_only_applies_to_every_new_session(
    open_session: AsyncMock, config: TendConfig
) -> None:
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=config,
        lan_only=True,
    )
    try:
        await stream._subscribe()
        assert open_session.await_args is not None
        assert open_session.await_args.kwargs == {
            "config": config,
            "lan_only": True,
            "fallback_target_supplier": None,
        }
        open_session.return_value.ended = True
        await stream._subscribe()
        assert open_session.await_count == 2
        assert open_session.await_args.kwargs == {
            "config": config,
            "lan_only": True,
            "fallback_target_supplier": None,
        }
    finally:
        await stream.close()


async def test_shared_session_passes_lazy_alias_lookup_without_calling_it(
    open_session: AsyncMock,
    config: TendConfig,
) -> None:
    fallback = AsyncMock(return_value=TendCameraTarget(destination="alias:mac1"))
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=config,
        fallback_target_supplier=fallback,
    )
    try:
        await asyncio.gather(stream._subscribe(), stream._subscribe())
        open_session.assert_awaited_once()
        assert open_session.await_args is not None
        assert open_session.await_args.kwargs["fallback_target_supplier"] is fallback
        fallback.assert_not_awaited()
    finally:
        await stream.close()


async def test_stream_reports_session_and_first_keyframe(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    events: list[tuple[str, str | float | int | None]] = []
    live._on_diagnostic = lambda event, value: events.append((event, value))
    open_session.return_value.media_path = "unknown"
    viewer = await live._subscribe()
    live._on_frame(PFRAME)
    assert events == [("start", None), ("consumers", 1)]
    open_session.return_value.media_path = "lan"
    live._on_frame(SPS + PPS + IDR)
    assert events[2] == ("transport", "lan")
    assert events[3][0] == "first_frame"
    assert isinstance(events[3][1], float)
    live._on_frame(b"")
    assert events.pop() == ("error", "VideoEnded")
    live._unsubscribe(viewer)
    assert events.pop() == ("consumers", 0)


@pytest.mark.parametrize(
    ("failure", "expected", "delay"),
    [
        (TendSourceError(RuntimeError("private"), retry_after=90), "retry after 90s", 90),
        (TendSourceError(PermissionError("private")), "PermissionError", 30),
        (OSError("private"), "OSError", 30),
        (TendSourceError(TimeoutError("private"), retry_after=10), "TimeoutError", 30),
    ],
)
async def test_preparation_pause_survives_idle_cleanup_and_resets_after_success(
    live: TendLiveStream, open_session: AsyncMock, failure: Exception, expected: str, delay: int
) -> None:
    target = TendCameraTarget(destination="account:camera")
    prepare = AsyncMock(side_effect=[failure, target, target])
    live._target_supplier = prepare
    with patch("tendcam.stream.monotonic", return_value=100) as clock:
        with pytest.raises(TendStreamError, match=expected) as result:
            await live._subscribe()
        assert "private" not in str(result.value)
        await live._close_if_idle()
        clock.return_value = 100 + delay - 1
        with pytest.raises(TendStreamError, match=expected):
            await live._subscribe()
        prepare.assert_awaited_once()
        open_session.assert_not_awaited()
        clock.return_value += 1
        await live._subscribe()
        assert prepare.await_count == 2
        open_session.return_value.ended = True
        await live._subscribe()
        assert prepare.await_count == 3
