"""Exercise the local RTSP stream over loopback."""

import asyncio
import struct
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import pytest

from tendcam import TendConfig
from tendcam.packets import RtpTrack, VideoFrame, nals
from tendcam.playout import AudioFrame
from tendcam.protocol import TendCameraTarget, TendStreamError
from tendcam.stream import TendLiveStream
from tendcam.viewer import Viewer
from tests.rtsp import RtspViewers
from tests.tend import IDR, PFRAME, PPS, SPS


@pytest.mark.parametrize("error_type", [OSError, asyncio.CancelledError])
async def test_failed_server_start_can_retry(
    live: TendLiveStream, error_type: type[OSError] | type[asyncio.CancelledError]
) -> None:
    with patch(
        "tendcam.rtsp.asyncio.start_server",
        autospec=True,
        side_effect=error_type,
    ):
        with pytest.raises(error_type):
            await live.source_url(audio=True)
        assert live._rtsp._server is None
    assert (await live.source_url(audio=True)).startswith("rtsp://127.0.0.1:")


async def test_source_matches_running_producer_during_slow_startup(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    started, resume = asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        started.set()
        await resume.wait()
        return TendCameraTarget(destination="alias:camera")

    live._target_supplier = wake
    url = await live.source_url(audio=True)
    producer_url = urlsplit(url)._replace(fragment="").geturl()
    async with RtspViewers() as clients:
        viewer = await clients.play(url, start=False)
        assert viewer.session.endswith(b";timeout=8")
        viewer.send("PLAY", producer_url)
        play_sequence = viewer.sequence
        await asyncio.wait_for(started.wait(), 1)
        assert await live.source_url(audio=True) == producer_url
        await viewer.request("OPTIONS", producer_url)
        assert viewer.status == 200
        open_session.assert_not_awaited()
        resume.set()
        reply = await viewer.read_response()
        assert viewer.status == 200
        assert f"CSeq: {play_sequence}\r\n".encode() in reply
        assert await live.source_url(audio=True) == producer_url
        open_session.assert_awaited_once()


async def test_consumers_share_session_and_disconnect_independently(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    url = await live.source_url(audio=True)
    async with RtspViewers() as client:
        first = await client.play(url)
        second = await client.play(url)
        assert first.status == second.status == 200
        assert len(live._viewers) == 2
        open_session.assert_awaited_once()
        live._on_frame(PFRAME)
        live._on_frame(SPS)
        live._on_frame(PPS)
        live._on_frame(IDR)
        expected = [SPS[4:], PPS[4:], IDR[4:]]
        assert await first.video(3) == expected
        assert await second.video(3) == expected
        first.close()
        for _ in range(100):
            if len(live._viewers) == 1:
                break
            await asyncio.sleep(0.001)
        assert len(live._viewers) == 1
        live._on_frame(PFRAME)
        assert await second.video(1) == [PFRAME[4:]]
        open_session.return_value.close.assert_not_awaited()
        second.close()


async def test_idle_session_is_closed(live: TendLiveStream, open_session: AsyncMock) -> None:
    with patch.object(live, "_idle_seconds", 0.01):
        async with RtspViewers() as client:
            response = await client.play(await live.source_url(audio=True))
            response.close()
        for _ in range(100):
            if open_session.return_value.close.await_count:
                break
            await asyncio.sleep(0.005)
    open_session.return_value.close.assert_awaited_once()
    assert live._session is None


@pytest.mark.parametrize(("idle_seconds", "delay"), [(20, 20), (None, 60)])
async def test_preload_without_a_reader_uses_the_camera_idle_timeout(
    live: TendLiveStream, idle_seconds: int | None, delay: int
) -> None:
    started, resume = asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        started.set()
        await resume.wait()
        return TendCameraTarget(destination="alias:camera")

    live._idle_seconds = idle_seconds
    live._target_supplier = wake
    assert await live.prepare_for_playback(preload_enabled=lambda: True)
    await asyncio.wait_for(started.wait(), 1)
    opening = live._opening
    assert opening is not None
    loop = asyncio.get_running_loop()
    before = loop.time()
    resume.set()
    await asyncio.wait_for(opening.task, 1)
    assert live._idle_timer is not None
    assert before + delay <= live._idle_timer.when() <= loop.time() + delay


async def test_unknown_path_never_connects_camera(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    url = urlsplit(await live.source_url(audio=True))
    assert url.hostname == "127.0.0.1"
    async with RtspViewers() as client:
        response = await client.play(f"rtsp://{url.netloc}/unknown")
        assert response.status == 404
    open_session.assert_not_awaited()


async def test_close_releases_nonreading_consumer(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    async with RtspViewers() as clients:
        await clients.play(await live.source_url(audio=True))
        live._on_frame(SPS)
        live._on_frame(PPS)
        for _ in range(60):
            live._on_frame(IDR + bytes(256 * 1024))
        await asyncio.sleep(0.1)
        await asyncio.wait_for(live.close(), 1)
        open_session.return_value.close.assert_awaited_once()
        assert not live._viewers


@pytest.mark.parametrize("with_video", [True, False])
@pytest.mark.parametrize("tracks", [("audio",), ("speaker",), ("audio", "speaker")])
async def test_audio_tracks_survive_missing_video_keyframes(
    live: TendLiveStream, open_session: AsyncMock, with_video: bool, tracks: tuple[str, ...]
) -> None:
    session = open_session.return_value
    url = await live.source_url(audio=True)
    async with RtspViewers() as clients, asyncio.timeout(2):
        video = await clients.play(url) if with_video else None
        if video:
            live._on_frame(SPS + PPS + IDR)
            await video.video(3)
        with patch("tendcam.video.FRAME_TIMEOUT", 0.12):
            listener = await clients.play(url, tracks=tracks)
            sink = session.audio.subscribe.call_args.args[0]
            for _ in range(5):
                if video:
                    live._on_frame(PFRAME)
                    assert await video.video(1) == [PFRAME[4:]]
                sink(AudioFrame(b"sound"))
                if "audio" in tracks:
                    channel, packet = await listener.packet()
                    assert channel == 0 and packet[12:] == b"sound"
                await asyncio.sleep(0.04)
            await listener.request("OPTIONS", url)
            assert listener.status == 200
            assert not session.ended
            session.ended = True
            live._on_frame(b"")
            assert await listener.reader.read() == b""
    session.audio.unsubscribe.assert_called_once_with(sink)
    open_session.assert_awaited_once()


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
    url = await live.source_url(audio=True)
    async with RtspViewers() as clients:
        viewer = await clients.play(url, start=False)
        viewer.send("PLAY", url)
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(live.close(), 1)
        assert cancelled.is_set()
        await asyncio.wait_for(viewer.reader.read(), 1)


@pytest.mark.parametrize("stage", ["token", "session"])
@pytest.mark.parametrize(
    ("preload", "cancel_caller"), [(False, False), (False, True), (True, False)]
)
async def test_close_cancels_pending_playback_preparation(
    live: TendLiveStream, open_session: AsyncMock, stage: str, preload: bool, cancel_caller: bool
) -> None:
    entered, stopping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def block(*args: object, **kwargs: object) -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopping.set()
            await release.wait()

    if stage == "token":
        live._token_supplier = AsyncMock(side_effect=block)
    else:
        open_session.side_effect = block
    playback = asyncio.create_task(live.prepare_for_playback(preload_enabled=lambda: preload))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        closing = asyncio.create_task(live.close())
        await asyncio.wait_for(stopping.wait(), 1)
        if cancel_caller:
            playback.cancel()
        release.set()
        await asyncio.wait_for(asyncio.shield(closing), 1)
        if cancel_caller:
            with pytest.raises(asyncio.CancelledError):
                await playback
        else:
            assert await playback is preload
        if stage == "token":
            open_session.assert_not_awaited()
    finally:
        release.set()
        playback.cancel()
        await asyncio.gather(playback, return_exceptions=True)


async def test_cancelled_close_finishes_cleanup(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def finish_close() -> None:
        started.set()
        await release.wait()

    open_session.return_value.close.side_effect = finish_close
    async with RtspViewers() as client:
        await client.play(await live.source_url(audio=True))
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


async def test_stalled_and_live_viewers_keep_the_same_picture_times(live: TendLiveStream) -> None:
    fast, slow = Viewer(), Viewer()
    live._viewers.update((fast, slow))

    def read(viewer: Viewer, track: RtpTrack) -> list[int]:
        result: list[int] = []
        while not viewer.frames.empty():
            frame = viewer.frames.get_nowait()
            assert frame is not None
            for packet in track.video(frame):
                result.append(struct.unpack_from(">I", packet, 8)[0])
        return result

    track = RtpTrack(0)
    times: list[int] = []
    with patch("tendcam.video.time") as clock:
        for i, frame in enumerate([SPS + PPS + IDR, PFRAME, PFRAME, PFRAME]):
            clock.monotonic_ns.return_value = 1_000_000_000 + i * 50_000_000
            live._on_frame(frame)
            times.extend(read(fast, track))
    assert read(slow, RtpTrack(0)) == times
    assert times == [90000, 90000, 90000, 94500, 99000, 103500]


def test_queue_end_survives_backpressure() -> None:
    viewer = Viewer()
    frame = VideoFrame(1, nals(PFRAME))
    for _ in range(viewer.frames.maxsize):
        viewer.put(frame)
    viewer.end()
    viewer.put(VideoFrame(2, nals(PFRAME)))
    queued = [viewer.frames.get_nowait() for _ in range(viewer.frames.qsize())]
    assert queued[-1] is None
    assert queued[:-1] == [frame] * (viewer.frames.maxsize - 1)


@pytest.mark.parametrize("stage", ["wake", "open"])
@pytest.mark.parametrize("mode", ["preload", "reconnect", "repeat_loss", "failed_retry"])
async def test_rtsp_reconnect_reuses_pending_startup(
    live: TendLiveStream, open_session: AsyncMock, stage: str, mode: str
) -> None:
    started, resume = asyncio.Event(), asyncio.Event()
    target = TendCameraTarget(destination="alias:camera")
    session = MagicMock(ended=False, close=AsyncMock())

    async def delayed(*args: object, **kwargs: object) -> object:
        started.set()
        await resume.wait()
        return target if stage == "wake" else session

    url = await live.source_url(audio=True)
    with patch("tendcam.stream.monotonic", return_value=100) as clock:
        if mode == "preload":
            open_session.side_effect = TendStreamError("Unavailable")
            await live.prepare_for_playback(preload_enabled=lambda: True)
            assert live._opening is not None
            with pytest.raises(TendStreamError, match="Unavailable"):
                await live._opening.task
            clock.return_value += 30
        else:
            await live.prepare_for_playback()
            async with RtspViewers() as clients:
                for _ in range(2 if mode == "repeat_loss" else 1):
                    playing = await clients.play(url)
                    assert playing.status == 200
                    open_session.return_value.ended = True
                    live._on_frame(b"")
                    assert await asyncio.wait_for(playing.reader.read(), 1) == b""
                    open_session.return_value = MagicMock(ended=False, close=AsyncMock())
                if mode == "failed_retry":
                    open_session.side_effect = TendStreamError("Unavailable")
                    assert (await clients.play(url)).status == 503
                if mode in ("repeat_loss", "failed_retry"):
                    clock.return_value += 29
                    with pytest.raises(TendStreamError):
                        await live.prepare_for_playback()
                    assert (await clients.play(url)).status == 503
                    clock.return_value += 1
        open_session.reset_mock()
        wake = AsyncMock(return_value=target)
        live._target_supplier = wake
        open_session.side_effect = None
        open_session.return_value = session
        if stage == "wake":
            wake.side_effect = delayed
        else:
            open_session.side_effect = delayed
        async with RtspViewers() as clients:
            initial = await clients.play(url, start=False)
            initial.send("PLAY", url)
            await asyncio.wait_for(started.wait(), 1)
            initial.close()
            async with asyncio.timeout(1):
                await asyncio.gather(*live._rtsp._clients)
            resume.set()
            assert (await clients.play(url)).status == 200
        wake.assert_awaited_once()
        open_session.assert_awaited_once()


@pytest.mark.parametrize("mode", ["direct", "preload", "reconnect"])
async def test_open_timeout_cancels_wake_and_delays_retry(
    live: TendLiveStream, open_session: AsyncMock, mode: str
) -> None:
    if mode == "reconnect":
        viewer = await live._subscribe()
        open_session.return_value.ended = True
        live._on_frame(b"")
        live._unsubscribe(viewer)
        open_session.reset_mock()
    wake = AsyncMock(side_effect=asyncio.Event().wait)
    live._target_supplier = wake
    async with asyncio.timeout(1):
        with patch("tendcam.stream._OPEN_TIMEOUT", 0.02):
            if mode == "preload":
                await live.prepare_for_playback(preload_enabled=lambda: True)
                assert live._opening is not None
                with pytest.raises(TimeoutError):
                    await live._opening.task
            else:
                with pytest.raises(TimeoutError):
                    await live._subscribe()
    assert live._target_task is None
    assert live._opening is None
    async with RtspViewers() as clients:
        assert (await clients.play(await live.source_url(audio=True))).status == 503
    wake.assert_awaited_once()
    open_session.assert_not_awaited()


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


async def test_settings_change_preserves_playback_and_shortens_idle_deadline(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    video_url = await live.source_url()
    audio_url = await live.source_url(audio=True)
    viewer = await live._subscribe(rtsp=True)
    live._on_frame(SPS + PPS + IDR)
    live._unsubscribe(viewer)
    initial = live._idle_timer
    assert initial is not None
    snapshot, report = MagicMock(), MagicMock()
    live.update_camera_settings(
        idle_seconds=20, prepare_on_disconnect=True, on_snapshot=snapshot, on_diagnostic=report
    )
    assert initial.cancelled()
    assert live._idle_timer is not None
    assert live._idle_timer.when() == pytest.approx(initial.when() - 40, abs=0.01)
    report.assert_any_call("first_frame", live._video.first_frame_seconds)
    assert await live.source_url() == video_url
    assert await live.source_url(audio=True) == audio_url
    viewer = await live._subscribe()
    live._on_frame(SPS + PPS + IDR)
    snapshot.assert_called_once_with(SPS + PPS + IDR)
    report.assert_any_call("consumers", 1)
    report.reset_mock()
    live.update_camera_settings(
        idle_seconds=None, prepare_on_disconnect=False, on_snapshot=None, on_diagnostic=None
    )
    live._on_frame(SPS + PPS + IDR)
    live._unsubscribe(viewer)
    assert live.snapshot_frame is None
    snapshot.assert_called_once()
    report.assert_not_called()
    open_session.assert_awaited_once()
    open_session.return_value.close.assert_not_awaited()
