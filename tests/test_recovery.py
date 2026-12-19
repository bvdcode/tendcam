"""Check frame timeouts and camera recovery across viewers."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import TendSourceError
from tendcam.protocol import TendCameraTarget, TendStreamError
from tendcam.stream import TendLiveStream
from tests.rtsp import RtspViewers
from tests.tend import IDR, PFRAME, PPS, SPS


async def test_signaling_loss_allows_fresh_connection(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    async with RtspViewers() as client:
        url = await live.source_url(audio=True)
        response = await client.play(url)
        open_session.return_value.ended = True
        live._on_frame(b"")
        assert await asyncio.wait_for(response.reader.read(), 1) == b""
        previous = open_session.return_value
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        response = await client.play(url)
        assert response.status == 200
        assert open_session.await_count == 2
        previous.close.assert_awaited_once()
        response.close()


@pytest.mark.parametrize("keypad", [False, True])
@pytest.mark.parametrize("initial_video", [False, True])
async def test_repeated_disconnects_wait_until_video_recovers(
    live: TendLiveStream, open_session: AsyncMock, keypad: bool, initial_video: bool
) -> None:
    wake = AsyncMock(return_value=TendCameraTarget(destination="alias:camera"))
    live._target_supplier = wake
    live._prepare_on_disconnect = keypad
    url = await live.source_url(audio=True)

    async def disconnect(*, video: bool) -> None:
        session = open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        viewer = await clients.play(url)
        assert viewer.status == 200
        if video:
            live._on_frame(SPS + PPS + IDR)
            await viewer.video(3)
        else:
            live._on_frame(SPS + PPS + PFRAME)
        session.ended = True
        live._on_frame(b"")
        live._on_frame(SPS + PPS + IDR)
        assert await asyncio.wait_for(viewer.reader.read(), 1) == b""

    with patch("tendcam.stream.monotonic", return_value=100) as clock:
        async with RtspViewers() as clients:
            await disconnect(video=initial_video)
            for attempt in (2, 3):
                await disconnect(video=False)
                clock.return_value += 29
                retry = await clients.play(url)
                assert retry.status == 503 and retry.sequence == 1
                with pytest.raises(TendStreamError):
                    await live.prepare_for_playback()
                assert wake.await_count == open_session.await_count == attempt
                clock.return_value += 1

            await disconnect(video=True)
            open_session.return_value = MagicMock(ended=False, close=AsyncMock())
            assert (await clients.play(url)).status == 200
            assert wake.await_count == open_session.await_count == 5


async def test_disconnects_before_rtsp_joins_also_limit_preload_retries(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    wake = AsyncMock(return_value=TendCameraTarget(destination="alias:camera"))
    live._target_supplier = wake
    live._prepare_on_disconnect = True
    for _ in range(2):
        session = open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        await live.prepare_for_playback(preload_enabled=lambda: True)
        assert live._opening is not None
        await asyncio.wait_for(live._opening.task, 1)
        session.ended = True
        live._on_frame(b"")
        live._on_frame(b"")
        await live._close_if_idle()

    await live.prepare_for_playback(preload_enabled=lambda: True)
    assert live._opening is None
    assert wake.await_count == open_session.await_count == 2


async def test_no_frames_discards_stalled_session(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    with patch("tendcam.stream._FRAME_TIMEOUT", 0.01):
        async with RtspViewers() as client:
            response = await client.play(await live.source_url(audio=True))
            assert await asyncio.wait_for(response.reader.read(), 1) == b""
            previous = open_session.return_value
            open_session.return_value = MagicMock(ended=False, close=AsyncMock())
            response = await client.play(await live.source_url(audio=True))
            assert response.status == 200
            assert open_session.await_count == 2
            previous.close.assert_awaited_once()
            response.close()


async def test_short_rtsp_readers_cannot_keep_a_stalled_session_alive(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    closed = asyncio.Event()
    previous = open_session.return_value
    previous.close.side_effect = closed.set
    url = await live.source_url(audio=True)
    with patch("tendcam.stream._FRAME_TIMEOUT", 0.5):
        async with RtspViewers() as clients:
            for _ in range(4):
                client = await clients.play(url)
                assert client.status == 200
                client.close()
                await asyncio.gather(*live._rtsp._clients)
            await asyncio.wait_for(closed.wait(), 1)
            previous.close.assert_awaited_once()
            open_session.assert_awaited_once()
            open_session.return_value = MagicMock(ended=False, close=AsyncMock())
            assert (await clients.play(url)).status == 200
            assert open_session.await_count == 2


async def test_video_frames_extend_only_the_current_session_deadline(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    viewer = await live._subscribe()
    previous = open_session.return_value
    timer = live._frame_timer
    assert timer is not None
    loop = asyncio.get_running_loop()
    with patch.object(loop, "time", return_value=timer.when() - 1) as clock:
        live._on_frame(SPS + PPS + IDR)
        timer.cancel()
        clock.return_value = timer.when()
        live._check_frames(previous)
        assert not previous.ended
        extended = live._frame_timer
        assert extended is not None and extended.when() > timer.when()

    previous.ended = True
    live._on_frame(b"")
    live._unsubscribe(viewer)
    current = open_session.return_value = MagicMock(ended=False, close=AsyncMock())
    await live._subscribe()
    assert extended.cancelled()
    current_timer = live._frame_timer
    assert current_timer is not None
    with patch.object(loop, "time", return_value=current_timer.when() + 1):
        live._check_frames(previous)
    assert not current.ended
    assert live._frame_timer is current_timer


async def test_short_readers_cannot_extend_an_unusable_keyframe(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    first = await live._subscribe()
    live._on_frame(SPS + PPS + IDR)
    live._unsubscribe(first)
    previous = open_session.return_value
    loop = asyncio.get_running_loop()
    start = loop.time()
    with patch.object(loop, "time", return_value=start) as clock:
        for offset in (5, 15, 25):
            clock.return_value = start + offset
            viewer = await live._subscribe()
            live._on_frame(PFRAME)
            assert not viewer.ready
            live._unsubscribe(viewer)
        open_session.assert_awaited_once()
        clock.return_value = start + 31
        live._on_frame(PFRAME)
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        replacement = await live._subscribe()
        previous.close.assert_awaited_once()
        assert open_session.await_count == 2
        live._on_frame(SPS + PPS + IDR)
        assert replacement.ready


async def test_missing_keyframe_preserves_viewers_already_receiving_video(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    current = open_session.return_value
    active = await live._subscribe()
    live._on_frame(SPS + PPS + IDR)
    assert active.ready
    loop = asyncio.get_running_loop()
    start = loop.time()
    with patch.object(loop, "time", return_value=start + 29) as clock:
        live._on_frame(PFRAME)
        clock.return_value = start + 31
        live._check_frames(current)
        waiting = await live._subscribe()
        live._on_frame(PFRAME)
        assert not current.ended and not active.closed.is_set()
        assert not waiting.ready
        open_session.assert_awaited_once()
        live._unsubscribe(active)
        assert current.ended and waiting.closed.is_set()


async def test_fresh_keyframe_resets_the_wait_for_a_new_viewer(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    active = await live._subscribe()
    live._on_frame(SPS + PPS + IDR)
    live._unsubscribe(active)
    loop = asyncio.get_running_loop()
    start = loop.time()
    with patch.object(loop, "time", return_value=start + 29) as clock:
        live._on_frame(IDR)
        clock.return_value = start + 31
        live._check_frames(open_session.return_value)
        viewer = await live._subscribe()
        live._on_frame(IDR)
        assert viewer.ready
        open_session.assert_awaited_once()


@pytest.mark.parametrize("failure", [TendStreamError("Camera unavailable"), OSError()])
async def test_direct_rtsp_retries_wait_after_session_failure(
    live: TendLiveStream, open_session: AsyncMock, failure: Exception
) -> None:
    wake = AsyncMock(return_value=TendCameraTarget(destination="alias:camera"))
    live._target_supplier = wake
    open_session.side_effect = [failure, open_session.return_value]
    url = await live.source_url(audio=True)
    with patch("tendcam.stream.monotonic", return_value=100) as clock:
        async with RtspViewers() as clients:
            first = await clients.play(url)
            assert first.status == 503 and first.sdp
            assert not live._viewers
            clock.return_value = 129
            for tracks in (("video", "audio", "speaker"), ("video",)):
                retry = await clients.play(url, tracks=tracks)
                assert retry.status == 503
                assert retry.sequence == 1
            wake.assert_awaited_once()
            open_session.assert_awaited_once()
            clock.return_value = 130
            assert (await clients.play(url)).status == 200
            assert wake.await_count == open_session.await_count == 2


async def test_token_retry_after_applies_to_direct_and_prepared_playback(
    live: TendLiveStream, open_session: AsyncMock
) -> None:

    token = AsyncMock(
        side_effect=[TendSourceError(RuntimeError("private"), retry_after=90), "token"]
    )
    live._token_supplier = token
    url = await live.source_url(audio=True)
    with patch("tendcam.stream.monotonic", return_value=100) as clock:
        async with RtspViewers() as clients:
            assert (await clients.play(url)).status == 503
            clock.return_value = 189
            with pytest.raises(TendStreamError, match="retry after 90s"):
                await live.prepare_for_playback()
            token.assert_awaited_once()
            open_session.assert_not_awaited()
            clock.return_value = 190
            assert (await clients.play(url)).status == 200
            open_session.assert_awaited_once()
