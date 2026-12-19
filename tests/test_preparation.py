"""Share camera preparation failures without repeating cloud wake requests."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import (
    TendCameraTarget,
    TendLiveStream,
    TendSourceError,
    TendStreamError,
)
from tests.tend import TEND_CONFIG

TARGET = TendCameraTarget(destination="account:camera")


@pytest.mark.parametrize("stage", ["wake", "token", "session"])
@pytest.mark.parametrize("disconnect", ["first", "second", "both"])
async def test_shared_startup_follows_remaining_viewers(stage: str, disconnect: str) -> None:
    entered, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
    session = MagicMock(ended=False, close=AsyncMock())

    async def delayed(*args: object, **kwargs: object) -> object:
        entered.set()
        try:
            await release.wait()
            return {"wake": TARGET, "token": "token", "session": session}[stage]
        finally:
            stopped.set()

    wake = AsyncMock(return_value=TARGET)
    token = AsyncMock(return_value="token")
    stream = TendLiveStream(wake, token, config=TEND_CONFIG, prepare_on_disconnect=True)
    readers: list[asyncio.Task[object]] = []
    try:
        with patch("tendcam.stream.TendSession.open") as opened:
            opened.return_value = session
            {"wake": wake, "token": token, "session": opened}[stage].side_effect = delayed
            readers.append(asyncio.create_task(stream._subscribe()))
            await asyncio.wait_for(entered.wait(), 1)
            readers.append(asyncio.create_task(stream._subscribe()))
            await asyncio.sleep(0)
            departing, remaining = readers
            if disconnect == "second":
                departing, remaining = remaining, departing
            departing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await departing
            assert not stopped.is_set()
            if disconnect == "both":
                remaining.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await remaining
                assert stopped.is_set()
                assert stream._target_task is None
                assert stream._opening is None
            else:
                release.set()
                viewer = await asyncio.wait_for(remaining, 1)
                assert stream._viewers == {viewer}
                token.assert_awaited_once()
                opened.assert_awaited_once()
            wake.assert_awaited_once()
    finally:
        release.set()
        await stream.close()
        await asyncio.gather(*readers, return_exceptions=True)


async def test_reader_arriving_during_cancellation_waits_for_cleanup() -> None:
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def wake() -> TendCameraTarget:
        if not started.is_set():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
        return TARGET

    prepare = AsyncMock(side_effect=wake)
    stream = TendLiveStream(prepare, AsyncMock(return_value="token"), config=TEND_CONFIG)
    try:
        with patch("tendcam.stream.TendSession.open") as opened:
            opened.return_value = MagicMock(ended=False, close=AsyncMock())
            async with asyncio.timeout(2), asyncio.TaskGroup() as readers:
                first = readers.create_task(stream._subscribe())
                await started.wait()
                first.cancel()
                await cleaning.wait()
                second = readers.create_task(stream._subscribe())
                await asyncio.sleep(0)
                prepare.assert_awaited_once()
                release.set()
            assert first.cancelled()
            assert second.result() in stream._viewers
            assert prepare.await_count == 2
            opened.assert_awaited_once()
    finally:
        release.set()
        await stream.close()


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
        open_session.return_value = MagicMock(ended=False, close=AsyncMock())
        await live._subscribe()
        assert prepare.await_count == 3
