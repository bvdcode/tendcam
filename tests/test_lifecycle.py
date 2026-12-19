"""Check preparation, cancellation and camera selection."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import TendSourceError
from tendcam.protocol import TendCameraTarget, TendStreamError
from tendcam.stream import TendLiveStream
from tests.rtsp import RtspViewers
from tests.tend import IDR, PPS, SPS, TEND_CONFIG


async def test_prepare_runs_once_for_concurrent_consumers_and_again_for_reconnect(
    open_session: AsyncMock,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def prepare() -> TendCameraTarget:
        entered.set()
        await release.wait()
        return TendCameraTarget(destination="alias:mac1")

    preparation = AsyncMock(side_effect=prepare)
    stream = TendLiveStream(preparation, AsyncMock(return_value="token"), config=TEND_CONFIG)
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
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        await stream._subscribe()
        assert preparation.await_count == 2
        assert open_session.await_count == 2
    finally:
        await stream.close()


async def test_preparation_is_passive_until_a_consumer_subscribes(
    open_session: AsyncMock,
) -> None:
    prepare = AsyncMock()
    token = AsyncMock(return_value="token")
    stream = TendLiveStream(prepare, token, config=TEND_CONFIG)
    try:
        assert (await stream.source_url(audio=True)).startswith("rtsp://127.0.0.1:")
        prepare.assert_not_awaited()
        token.assert_not_awaited()
        open_session.assert_not_awaited()
    finally:
        await stream.close()


async def test_close_cancels_pending_wake_before_token_or_camera_session(
    open_session: AsyncMock,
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
    stream = TendLiveStream(prepare, token, config=TEND_CONFIG)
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
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        await release.wait()
        return TendCameraTarget(destination="alias:mac1")

    preparation = AsyncMock(side_effect=prepare)
    stream = TendLiveStream(preparation, AsyncMock(return_value="token"), config=TEND_CONFIG)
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
) -> None:

    token = AsyncMock(return_value="token")
    stream = TendLiveStream(
        AsyncMock(side_effect=TendSourceError(LookupError("private"))), token, config=TEND_CONFIG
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
) -> None:
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def cleanup() -> None:
        cleanup_started.set()
        await release_cleanup.wait()

    prepare = AsyncMock()
    token = AsyncMock(return_value="token")
    stream = TendLiveStream(prepare, token, config=TEND_CONFIG)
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
        async with RtspViewers() as client:
            response = await client.play(await live.source_url(audio=True))
            live._on_frame(SPS + PPS + IDR)
            assert await response.video(3) == [SPS[4:], PPS[4:], IDR[4:]]
            response.close()
        await asyncio.wait_for(closed.wait(), 1)
    open_session.return_value.close.assert_awaited_once()


async def test_lan_only_applies_to_every_new_session(open_session: AsyncMock) -> None:
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=TEND_CONFIG,
        lan_only=True,
    )
    try:
        await stream._subscribe()
        assert open_session.await_args is not None
        assert open_session.await_args.kwargs == {
            "config": TEND_CONFIG,
            "lan_only": True,
            "fallback_target_supplier": None,
        }
        open_session.return_value.ended = True
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        await stream._subscribe()
        assert open_session.await_count == 2
        assert open_session.await_args.kwargs == {
            "config": TEND_CONFIG,
            "lan_only": True,
            "fallback_target_supplier": None,
        }
    finally:
        await stream.close()


async def test_shared_session_passes_lazy_alias_lookup_without_calling_it(
    open_session: AsyncMock,
) -> None:
    fallback = AsyncMock(return_value=TendCameraTarget(destination="alias:mac1"))
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=TEND_CONFIG,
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
