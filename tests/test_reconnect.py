import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import TendSourceError
from tendcam.protocol import TendCameraTarget, TendStreamError
from tendcam.stream import TendLiveStream
from tests.rtsp import RtspViewers
from tests.tend import TEND_CONFIG

TARGET = TendCameraTarget(destination="account:camera")


@pytest.mark.parametrize("resume_before_retry", [False, True])
async def test_direct_rtsp_reuses_the_first_keypad_wake(
    live: TendLiveStream, open_session: AsyncMock, resume_before_retry: bool
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        await release.wait()
        return TARGET

    live._prepare_on_disconnect = True
    live._target_supplier = wake = AsyncMock(side_effect=prepare)
    live._token_supplier = token = AsyncMock(return_value="token")
    url = await live.source_url(audio=True)
    async with RtspViewers() as clients, asyncio.timeout(2):
        first = await clients.play(url, start=False)
        wake.assert_not_awaited()
        first.send("PLAY", url)
        await started.wait()
        first.close()
        await asyncio.gather(*live._rtsp._clients)
        await live.close_source(audio=False)
        assert live._opening is not None
        waiting = live._opening.rtsp_retry
        assert waiting is not None
        if resume_before_retry:
            assert live._target_task is not None
            release.set()
            await asyncio.wait((live._target_task,))
        token.assert_not_awaited()
        open_session.assert_not_awaited()
        retry = await clients.play(url, start=False)
        retry.send("PLAY", url)
        await waiting.wait()
        assert live._idle_timer is None
        release.set()
        await retry.read_response()
        assert retry.status == 200
        wake.assert_awaited_once()
        token.assert_awaited_once()
        open_session.assert_awaited_once()


@pytest.mark.parametrize("cleanup", ["idle", "remove", "shutdown", "disable"])
async def test_abandoned_rtsp_keypad_wake_is_bounded(
    live: TendLiveStream, open_session: AsyncMock, cleanup: str
) -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return TARGET

    live._prepare_on_disconnect = True
    live._idle_seconds = 0.05 if cleanup == "idle" else 20
    live._target_supplier = prepare
    live._token_supplier = token = AsyncMock()
    url = await live.source_url(audio=True)
    async with RtspViewers() as clients, asyncio.timeout(2):
        first = await clients.play(url, start=False)
        first.send("PLAY", url)
        await started.wait()
        first.close()
        await asyncio.gather(*live._rtsp._clients)
        assert not cancelled.is_set()
        opening = live._opening
        assert opening is not None
        if cleanup == "remove":
            await live.close_source(audio=True)
        elif cleanup == "shutdown":
            await live.close()
        elif cleanup == "disable":
            live.update_camera_settings(
                idle_seconds=None, prepare_on_disconnect=False, on_snapshot=None, on_diagnostic=None
            )
        await asyncio.wait((opening.task,))
        assert cancelled.is_set()
        assert live._opening is None
        assert live._target_task is None
        assert live._idle_timer is None
        token.assert_not_awaited()
        open_session.assert_not_awaited()


async def test_reconnect_reuses_preparation_started_at_session_loss(
    open_session: AsyncMock,
) -> None:
    prepare = AsyncMock(return_value=TARGET)
    stream = TendLiveStream(
        prepare, AsyncMock(return_value="token"), config=TEND_CONFIG, prepare_on_disconnect=True
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        started.set()
        await release.wait()
        return TARGET

    try:
        original = await stream._subscribe()
        prepare.side_effect = wake
        open_session.return_value.ended = True
        stream._on_frame(b"")
        stream._on_frame(b"")
        stream._unsubscribe(original)
        await asyncio.wait_for(started.wait(), 1)
        prepare.assert_awaited()
        assert prepare.await_count == 2

        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        reconnect = asyncio.create_task(stream._subscribe())
        await asyncio.sleep(0)
        assert not reconnect.done()
        assert prepare.await_count == 2
        release.set()
        await asyncio.wait_for(reconnect, 1)

        assert prepare.await_count == 2
        assert open_session.await_count == 2
        assert stream._target_task is None
    finally:
        await stream.close()


@pytest.mark.parametrize(("enabled", "with_viewer"), [(False, True), (True, False)])
async def test_session_loss_without_keypad_demand_stays_passive(
    open_session: AsyncMock, enabled: bool, with_viewer: bool
) -> None:
    prepare = AsyncMock(return_value=TARGET)
    stream = TendLiveStream(
        prepare, AsyncMock(return_value="token"), config=TEND_CONFIG, prepare_on_disconnect=enabled
    )
    try:
        viewer = await stream._subscribe()
        if not with_viewer:
            stream._unsubscribe(viewer)
        open_session.return_value.ended = True

        stream._on_frame(b"")
        await asyncio.sleep(0)

        prepare.assert_awaited_once()
        open_session.assert_awaited_once()
    finally:
        await stream.close()


@pytest.mark.parametrize("rtsp", [False, True])
@pytest.mark.parametrize("retry_started", [False, True])
async def test_only_removing_the_reconnecting_source_cancels_keypad_wake(
    live: TendLiveStream, open_session: AsyncMock, rtsp: bool, retry_started: bool
) -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return TARGET

    live._prepare_on_disconnect = True
    original = await live._subscribe(rtsp=rtsp)
    live._target_supplier = wake
    live._token_supplier = token = AsyncMock()
    open_session.return_value.ended = True
    live._on_frame(b"")
    live._unsubscribe(original)
    async with asyncio.timeout(2):
        await started.wait()
        if retry_started:
            reader = asyncio.create_task(live._subscribe(rtsp=rtsp))
            await asyncio.sleep(0)
            assert live._opening is not None
            reader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reader
        await live.close_source(audio=not rtsp)
        assert not stopped.is_set()
        await live.close_source(audio=rtsp)
        assert stopped.is_set()
        assert live._target_task is None
        assert live._opening is None
        token.assert_not_awaited()
        open_session.assert_awaited_once()


@pytest.mark.parametrize("keep", ["reader", "preload", "active"])
async def test_remaining_source_can_finish_reconnecting(
    live: TendLiveStream, open_session: AsyncMock, keep: str
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        started.set()
        await release.wait()
        return TARGET

    live._prepare_on_disconnect = True
    original = await live._subscribe(rtsp=True)
    await live.prepare_for_playback(
        preload_enabled=lambda: keep == "preload", playback_active=lambda: keep == "active"
    )
    live._target_supplier = prepare = AsyncMock(side_effect=wake)
    open_session.return_value.ended = True
    live._on_frame(b"")
    live._unsubscribe(original)
    open_session.return_value = MagicMock(ended=False, close=AsyncMock())
    async with asyncio.timeout(2):
        await started.wait()
        retry = asyncio.create_task(live._subscribe(rtsp=keep != "reader"))
        await asyncio.sleep(0)
        opening = live._opening
        assert opening is not None
        if keep != "reader":
            retry.cancel()
            with pytest.raises(asyncio.CancelledError):
                await retry
        await live.close_source(audio=True)
        release.set()
        await opening.task
        if keep == "reader":
            live._unsubscribe(await retry)
        prepare.assert_awaited_once()
        assert open_session.await_count == 2


async def test_removal_cancels_preparation_before_any_retry_subscribes(
    open_session: AsyncMock,
) -> None:
    started, stopped = asyncio.Event(), asyncio.Event()
    prepare = AsyncMock(return_value=TARGET)
    stream = TendLiveStream(
        prepare, AsyncMock(return_value="token"), config=TEND_CONFIG, prepare_on_disconnect=True
    )

    async def wake() -> TendCameraTarget:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return TARGET

    await stream._subscribe()
    prepare.side_effect = wake
    open_session.return_value.ended = True
    stream._on_frame(b"")
    await asyncio.wait_for(started.wait(), 1)

    await asyncio.wait_for(stream.close(), 1)

    assert stopped.is_set()
    assert stream._target_task is None
    open_session.assert_awaited_once()


async def test_idle_cleanup_discards_prepared_target_before_a_later_viewer(
    open_session: AsyncMock,
) -> None:
    prepare = AsyncMock(return_value=TARGET)
    stream = TendLiveStream(
        prepare, AsyncMock(return_value="token"), config=TEND_CONFIG, prepare_on_disconnect=True
    )
    try:
        viewer = await stream._subscribe()
        open_session.return_value.ended = True
        stream._on_frame(b"")
        await asyncio.sleep(0)
        assert prepare.await_count == 2
        stream._unsubscribe(viewer)

        await stream._close_if_idle()
        assert stream._target_task is None
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        await stream._subscribe()

        assert prepare.await_count == 3
        assert open_session.await_count == 2
    finally:
        await stream.close()


@pytest.mark.parametrize(("idle_seconds", "window"), [(20, 20), (None, 60)])
@pytest.mark.parametrize("expired", [False, True])
async def test_only_reconnects_inside_the_idle_window_survive_reader_cancellation(
    open_session: AsyncMock, idle_seconds: int | None, window: int, expired: bool
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        entered.set()
        await release.wait()
        return TARGET

    prepare = AsyncMock(return_value=TARGET)
    stream = TendLiveStream(
        prepare,
        AsyncMock(return_value="token"),
        config=TEND_CONFIG,
        idle_seconds=idle_seconds,
        prepare_on_disconnect=idle_seconds is not None,
    )
    try:
        with patch("tendcam.stream.monotonic", return_value=100) as clock:
            viewer = await stream._subscribe()
            prepare.side_effect = wake
            open_session.return_value.ended = True
            stream._on_frame(b"")
            stream._unsubscribe(viewer)
            open_session.return_value = MagicMock(ended=False, close=AsyncMock())
            clock.return_value += window
            if expired:
                await stream._close_if_idle()
                entered.clear()
            else:
                clock.return_value -= 1
            reader = asyncio.create_task(stream._subscribe())
            await asyncio.wait_for(entered.wait(), 1)
            clock.return_value += 2
            reader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reader
            if expired:
                assert stream._opening is None
                assert stream._target_task is None
                open_session.assert_awaited_once()
            else:
                opening = stream._opening
                assert opening is not None
                release.set()
                await asyncio.wait_for(opening.task, 1)
                assert open_session.await_count == 2
                assert prepare.await_count == 2
    finally:
        await stream.close()


async def test_preparation_failure_retains_cooldown_for_the_retry(
    open_session: AsyncMock,
) -> None:
    prepare = AsyncMock(return_value=TARGET)
    stream = TendLiveStream(
        prepare,
        AsyncMock(return_value="token"),
        config=TEND_CONFIG,
        prepare_on_disconnect=True,
    )
    try:
        viewer = await stream._subscribe()
        prepare.side_effect = TendSourceError(RuntimeError("private"), retry_after=90)
        open_session.return_value.ended = True
        stream._on_frame(b"")
        stream._unsubscribe(viewer)
        await asyncio.sleep(0)

        with pytest.raises(TendStreamError, match=r"RuntimeError.*retry after 90s"):
            await stream._subscribe()

        assert prepare.await_count == 2
        assert stream._target_task is None
        open_session.assert_awaited_once()
    finally:
        await stream.close()


@pytest.mark.parametrize("rtsp_starts", [False, True])
@pytest.mark.parametrize("rtsp_leaves", [False, True])
async def test_mixed_readers_share_keypad_wake_across_retry(
    live: TendLiveStream, open_session: AsyncMock, rtsp_starts: bool, rtsp_leaves: bool
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        await release.wait()
        return TARGET

    live._prepare_on_disconnect = True
    live._target_supplier = wake = AsyncMock(side_effect=prepare)
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        first = group.create_task(live._subscribe(rtsp=rtsp_starts))
        await started.wait()
        second = group.create_task(live._subscribe(rtsp=not rtsp_starts))
        await asyncio.sleep(0)
        assert live._opening is not None and live._opening.waiters == 2
        readers = {rtsp_starts: first, not rtsp_starts: second}
        for audio in (rtsp_leaves, not rtsp_leaves):
            readers[audio].cancel()
            with pytest.raises(asyncio.CancelledError):
                await readers[audio]
        release.set()
        viewer = await live._subscribe(rtsp=True)
        live._unsubscribe(viewer)
    wake.assert_awaited_once()
    open_session.assert_awaited_once()


@pytest.mark.parametrize("remove", [False, True])
async def test_http_reader_does_not_extend_or_restore_keypad_retry(
    live: TendLiveStream, open_session: AsyncMock, remove: bool
) -> None:
    started = asyncio.Event()

    async def prepare() -> TendCameraTarget:
        started.set()
        await asyncio.Event().wait()
        return TARGET

    live._prepare_on_disconnect = True
    live._target_supplier = prepare
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        sound = group.create_task(live._subscribe(rtsp=True))
        await started.wait()
        sound.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sound
        initial_timer = live._idle_timer
        assert initial_timer is not None
        deadline = initial_timer.when()
        for _ in range(2):
            video = group.create_task(live._subscribe())
            await asyncio.sleep(0)
            active_timer = live._idle_timer
            assert active_timer is None
            video.cancel()
            with pytest.raises(asyncio.CancelledError):
                await video
            timer = live._idle_timer
            assert timer is not None and timer.when() == deadline
        video = group.create_task(live._subscribe())
        await asyncio.sleep(0)
        opening = live._opening
        assert opening is not None and opening.waiters == 1
        if remove:
            await live.close_source(audio=True)
        else:
            opening.rtsp_retry_until = asyncio.get_running_loop().time()
        assert not opening.task.done()
        video.cancel()
        with pytest.raises(asyncio.CancelledError):
            await video
        assert live._opening is None and live._target_task is None
        open_session.assert_not_awaited()


async def test_late_camera_connection_preserves_remaining_keypad_idle_time(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    connecting, connected = asyncio.Event(), asyncio.Event()

    async def connect(*args: object, **kwargs: object) -> MagicMock:
        connecting.set()
        await connected.wait()
        return MagicMock(ended=False, close=AsyncMock())

    live._prepare_on_disconnect = True
    open_session.side_effect = connect
    async with asyncio.timeout(2):
        reader = asyncio.create_task(live._subscribe(rtsp=True))
        await connecting.wait()
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
        opening, timer = live._opening, live._idle_timer
        assert opening is not None and timer is not None
        connected.set()
        await opening.task
        assert live._session is not None
        assert live._idle_timer is not None
        assert live._idle_timer.when() == timer.when()
