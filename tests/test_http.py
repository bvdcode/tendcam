"""Exercise the HTTP video source and simultaneous RTSP playback."""

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import pytest
from aiohttp import ClientSession, web

from tendcam.audio import TendAudio
from tendcam.protocol import TendCameraTarget, TendStreamError
from tendcam.rtsp import RtspClient
from tendcam.stream import TendLiveStream
from tests.rtsp import RtspViewers
from tests.tend import IDR, PFRAME, PPS, SPS


@pytest.mark.parametrize("error_type", [OSError, asyncio.CancelledError])
async def test_failed_server_start_releases_runner_and_can_retry(
    live: TendLiveStream, error_type: type[OSError] | type[asyncio.CancelledError]
) -> None:
    with patch(
        "tendcam.http_video.web.TCPSite.start",
        autospec=True,
        side_effect=error_type,
    ) as start:
        with pytest.raises(error_type):
            await live.source_url()
        assert start.call_args.args[0]._runner.server is None
        assert live._http._runner is None
    assert (await live.source_url()).startswith("http://127.0.0.1:")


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


async def test_http_and_rtsp_share_video_but_only_rtsp_subscribes_to_audio(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    session = open_session.return_value
    video_url = await live.source_url()
    assert video_url.endswith(".h264")
    assert live._rtsp._server is None
    async with (
        ClientSession() as client,
        RtspViewers() as viewers,
        client.get(video_url) as response,
    ):
        assert response.status == 200
        assert response.content_type == "video/h264"
        assert response.headers["Cache-Control"] == "no-store"
        session.audio.subscribe.assert_not_called()
        live._on_frame(SPS)
        live._on_frame(PPS)
        url = await live.source_url(audio=True)
        listener = await viewers.play(url, tracks=("video", "audio"))
        session.audio.subscribe.assert_called_once()
        open_session.assert_awaited_once()
        live._on_frame(IDR)
        expected = SPS + PPS + IDR
        assert await asyncio.wait_for(response.content.readexactly(len(expected)), 1) == expected
        assert await listener.video(3) == [SPS[4:], PPS[4:], IDR[4:]]
        await live.close_source(audio=True)
        session.audio.unsubscribe.assert_called_once()
        live._on_frame(PFRAME)
        assert await asyncio.wait_for(response.content.readexactly(len(PFRAME)), 1) == PFRAME
        session.close.assert_not_awaited()
        assert await live.source_url() == video_url


async def test_close_source_during_rtsp_teardown_releases_audio_and_keeps_http(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    draining = asyncio.Event()
    session = open_session.return_value
    session.audio = audio = TendAudio(MagicMock(), MagicMock(), lan_only=False)

    async def play(client: RtspClient) -> None:
        try:
            await live._handle_rtsp(client)
        finally:
            draining.set()
            await asyncio.Event().wait()

    live._rtsp._play = play
    async with (
        asyncio.timeout(2),
        ClientSession() as http,
        http.get(await live.source_url()) as response,
        RtspViewers() as viewers,
    ):
        url = await live.source_url(audio=True)
        with patch.object(audio, "_run_session", asyncio.Event().wait):
            try:
                listener = await viewers.play(url, tracks=("audio", "speaker"))
                task = audio._task
                assert task is not None and len(audio._listeners) == 1
                await listener.request("TEARDOWN", url)
                await draining.wait()
                await live.close_source(audio=True)
                assert not live._rtsp._clients
                assert not audio._listeners
                await asyncio.wait((task,))
                assert task.cancelled()
                session.close.assert_not_awaited()
                frame = SPS + PPS + IDR
                live._on_frame(frame)
                assert await response.content.readexactly(len(frame)) == frame
            finally:
                await audio.close()


async def test_http_disconnect_keeps_rtsp_and_its_playback_preferences(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    await live.prepare_for_playback(
        audio=True, preload_enabled=lambda: True, playback_active=lambda: True
    )
    await live.prepare_for_playback(
        audio=False, preload_enabled=lambda: False, playback_active=lambda: False
    )
    assert live._preloading and live._in_use
    async with ClientSession() as client, RtspViewers() as viewers:
        listener = await viewers.play(await live.source_url(audio=True), tracks=("video", "audio"))
        async with client.get(await live.source_url()):
            await live.close_source(audio=False)
        assert live._preloading and live._in_use
        live._on_frame(SPS + PPS + IDR)
        assert await listener.video(3) == [SPS[4:], PPS[4:], IDR[4:]]
        open_session.return_value.audio.unsubscribe.assert_not_called()
        open_session.assert_awaited_once()
        await live.close_source(audio=True)
        assert (live._preloading, live._in_use) == (False, False)


async def test_removing_preloaded_source_stops_its_unneeded_startup(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return TendCameraTarget(opener_serial="door-1")

    live._target_supplier = prepare
    await live.prepare_for_playback(audio=True, preload_enabled=lambda: True)
    await asyncio.wait_for(started.wait(), 1)
    await asyncio.wait_for(live.close_source(audio=True), 1)
    assert cancelled.is_set()
    open_session.assert_not_awaited()


async def test_removing_one_source_during_startup_does_not_restart_its_player(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def access_token() -> str:
        entered.set()
        await release.wait()
        return "token"

    live._token_supplier = access_token
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        sound = group.create_task(live.prepare_for_playback(audio=True))
        await entered.wait()
        await live.close_source(audio=True)
        video = group.create_task(live.prepare_for_playback())
        release.set()

    assert video.result() is True
    assert sound.result() is False
    open_session.assert_awaited_once()


async def test_cancelled_source_removal_retires_http_without_interrupting_rtsp(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    url = await live.source_url()
    runner = live._http._runner
    assert runner is not None
    cleanup = type(runner).cleanup

    async def pause_cleanup(server: web.AppRunner) -> None:
        started.set()
        await release.wait()
        await cleanup(server)

    async with (
        asyncio.timeout(3),
        ClientSession() as http,
        http.get(url),
        RtspViewers() as clients,
    ):
        listener = await clients.play(await live.source_url(audio=True))
        try:
            with patch.object(web.AppRunner, "cleanup", pause_cleanup):
                close = asyncio.create_task(live.close_source(audio=False))
                await started.wait()
                close.cancel()
                await asyncio.sleep(0)
                close.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await close
            assert runner.server is None
            assert [viewer.rtsp for viewer in live._viewers] == [True]
            live._on_frame(SPS + PPS + IDR)
            assert await listener.video(3) == [SPS[4:], PPS[4:], IDR[4:]]
            assert await live.source_url() != url
            open_session.assert_awaited_once()
        finally:
            if runner.server is not None:
                await cleanup(runner)


@pytest.mark.parametrize("audio", [False, True])
async def test_reopen_queued_after_source_removal_uses_a_live_listener(
    live: TendLiveStream, audio: bool
) -> None:
    await live.source_url(audio=audio)
    _, url = await asyncio.gather(live.close_source(audio=audio), live.source_url(audio=audio))
    async with asyncio.timeout(2), ClientSession() as http, RtspViewers() as clients:
        if audio:
            assert (await clients.play(url)).status == 200
        else:
            async with http.get(url) as response:
                assert response.status == 200
