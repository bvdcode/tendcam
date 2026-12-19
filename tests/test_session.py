"""Failure and cancellation coverage for camera connection ownership."""

import asyncio
import struct
from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam.protocol import (
    CxsPacket,
    MediaOffer,
    TendCameraTarget,
    TendStreamError,
    encode_cxs_packet,
    store_properties,
)
from tendcam.session import TendSession
from tendcam.stream import TendLiveStream
from tests.tend import TEND_CONFIG


@pytest.fixture
def connection() -> Generator[MagicMock, None, None]:
    with patch("tendcam.session.CxsConnection") as factory:
        connection = factory.return_value
        connection.login = AsyncMock()
        connection.command = AsyncMock()
        connection.aclose = AsyncMock()
        connection.properties = {
            "device-info-list": "alias:mac1,AES=0123456789abcdef+GSN=other+LIP=192.0.2.1\n"
            "alias:mac2,AES=0123456789abcdef+GSN=door-1+LIP=192.0.2.2"
        }
        yield connection


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("host", [b"\xff", b"relay..example"])
async def test_invalid_relay_encoding_follows_stream_startup_policy(
    connection: MagicMock, preload: bool, host: bytes
) -> None:
    packet = CxsPacket(411, source=b"rtp://" + host + b":5000")
    connection.request = AsyncMock(return_value=("id", packet))
    live = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=TEND_CONFIG,
    )
    try:
        if preload:
            assert await live.prepare_for_playback(preload_enabled=lambda: True)
            assert live._opening is not None
            with pytest.raises(TendStreamError):
                await live._opening.task
            assert await live.prepare_for_playback(preload_enabled=lambda: True)
        else:
            with pytest.raises(TendStreamError):
                await live.prepare_for_playback()
        connection.request.assert_awaited_once()
        connection.aclose.assert_awaited_once()
    finally:
        await live.close()


async def test_invalid_session_data_is_sanitized_and_delays_retries() -> None:
    wake = AsyncMock(return_value=TendCameraTarget(opener_serial="door-1"))
    live = TendLiveStream(wake, AsyncMock(return_value="token"), config=TEND_CONFIG)
    try:
        with patch.object(TendSession, "open", side_effect=ValueError("private")):
            with pytest.raises(TendStreamError, match="Invalid camera session data") as error:
                await live.prepare_for_playback()
            assert "private" not in str(error.value)
            assert await live.prepare_for_playback(preload_enabled=lambda: True)
        wake.assert_awaited_once()
    finally:
        await live.close()


async def test_invalid_cxs_session_options_share_preload_cooldown() -> None:
    redirect = asyncio.StreamReader()
    redirect.feed_data(encode_cxs_packet(CxsPacket(519, b"redirectHost=broker.example")))
    broker = asyncio.StreamReader()
    body = store_properties({"sid": "test", "device-info-list": "alias:mac,GSN=door-1"})
    reply = bytearray(encode_cxs_packet(CxsPacket(519, body)))
    struct.pack_into("<H", reply, 4, 15)
    broker.feed_data(reply)
    writer = MagicMock(drain=AsyncMock(), wait_closed=AsyncMock())
    wake = AsyncMock(return_value=TendCameraTarget(opener_serial="door-1"))
    token = AsyncMock(return_value="token")
    live = TendLiveStream(wake, token, config=TEND_CONFIG)
    try:
        with patch(
            "tendcam.signaling.asyncio.open_connection",
            side_effect=[(redirect, writer), (broker, writer)],
        ):
            assert await live.prepare_for_playback(preload_enabled=lambda: True)
            assert live._opening is not None
            with pytest.raises(TendStreamError, match="Invalid CXS packet options"):
                await live._opening.task
            with pytest.raises(TendStreamError, match="prepare for live video"):
                await live.prepare_for_playback()
        wake.assert_awaited_once()
        token.assert_awaited_once()
        writer.wait_closed.assert_awaited_once()
    finally:
        await live.close()


@pytest.fixture
def transport() -> Generator[MagicMock, None, None]:
    with (
        patch("tendcam.session.MediaTransport") as factory,
        patch(
            "tendcam.session.request_video",
            AsyncMock(
                return_value=MediaOffer("relay.example", 30000, "0123456789abcdef", "LOG-test")
            ),
        ),
    ):
        factory.return_value.punch = AsyncMock()
        yield factory.return_value


async def test_session_selects_camera_and_closes(
    connection: MagicMock, transport: MagicMock
) -> None:
    session = await TendSession.open(
        TendCameraTarget(opener_serial="door-1"), "token", MagicMock(), config=TEND_CONFIG
    )
    connection.command.assert_any_await("start-video-receive|alias|9|", "alias:mac2", "LOG-test")
    await session.close()
    transport.close.assert_called_once()
    connection.aclose.assert_awaited_once()


async def test_missing_camera_releases_signaling(connection: MagicMock) -> None:
    with pytest.raises(TendStreamError, match="not listed"):
        await TendSession.open(
            TendCameraTarget(opener_serial="missing"), "token", MagicMock(), config=TEND_CONFIG
        )
    connection.aclose.assert_awaited_once()


async def test_failed_punch_is_released_before_retry(
    connection: MagicMock, transport: MagicMock
) -> None:
    transport.punch.side_effect = [TendStreamError("UDP failed"), None]
    with patch("tendcam.session._RETRY_DELAY", 0):
        session = await TendSession.open(
            TendCameraTarget(opener_serial="door-1"), "token", MagicMock(), config=TEND_CONFIG
        )
    assert transport.punch.await_count == 2
    transport.close.assert_called_once()
    connection.command.assert_any_await("stop-video-receive|alias|9|", "alias:mac2", "LOG-test")
    await session.close()


async def test_cancelled_remote_stop_still_releases_resources(
    connection: MagicMock, transport: MagicMock
) -> None:
    session = await TendSession.open(
        TendCameraTarget(opener_serial="door-1"), "token", MagicMock(), config=TEND_CONFIG
    )
    stopping = asyncio.Event()

    async def wait_for_stop(*args: object) -> None:
        stopping.set()
        await asyncio.Event().wait()

    connection.command.side_effect = wait_for_stop
    closing = asyncio.create_task(session.close())
    await stopping.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    transport.close.assert_called_once()
    connection.aclose.assert_awaited_once()
    assert session.ended


async def test_hung_remote_stop_is_bounded(connection: MagicMock, transport: MagicMock) -> None:
    session = await TendSession.open(
        TendCameraTarget(opener_serial="door-1"), "token", MagicMock(), config=TEND_CONFIG
    )

    async def hang(*args: object) -> None:
        await asyncio.Event().wait()

    connection.command.side_effect = hang
    with patch("tendcam.session._STOP_TIMEOUT", 0.01):
        await asyncio.wait_for(session.close(), 1)
    transport.close.assert_called_once()
    connection.aclose.assert_awaited_once()


async def test_cancelled_setup_releases_offer(connection: MagicMock, transport: MagicMock) -> None:
    punching = asyncio.Event()

    async def hang(*args: object) -> None:
        punching.set()
        await asyncio.Event().wait()

    transport.punch.side_effect = hang
    opening = asyncio.create_task(
        TendSession.open(
            TendCameraTarget(opener_serial="door-1"), "token", MagicMock(), config=TEND_CONFIG
        )
    )
    await punching.wait()
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    transport.close.assert_called_once()
    connection.command.assert_any_await("stop-video-receive|alias|9|", "alias:mac2", "LOG-test")
    connection.aclose.assert_awaited_once()


async def test_session_passes_lan_policy_to_transport(connection: MagicMock) -> None:
    with (
        patch("tendcam.session.MediaTransport") as factory,
        patch("tendcam.session.request_video", new_callable=AsyncMock) as offer,
    ):
        offer.return_value = MediaOffer("relay.example", 30000, "0123456789abcdef", "LOG-test")
        factory.return_value.punch = AsyncMock()
        session = await TendSession.open(
            TendCameraTarget(opener_serial="door-1"),
            "token",
            MagicMock(),
            config=TEND_CONFIG,
            lan_only=True,
        )
        assert factory.call_args.kwargs == {"lan_only": True}
        await session.close()


async def test_session_selects_exact_destination_among_unattached_cameras(
    connection: MagicMock, transport: MagicMock
) -> None:
    connection.properties = {
        "device-info-list": "account:mac1,AES=0123456789abcdef+LIP=192.0.2.1\n"
        "account:mac2,AES=0123456789abcdef+LIP=192.0.2.2"
    }
    session = await TendSession.open(
        TendCameraTarget(destination="account:mac2"), "token", MagicMock(), config=TEND_CONFIG
    )
    assert session._transport is transport
    assert session._camera is not None
    assert session._camera.destination == "account:mac2"
    connection.command.assert_any_await(
        "start-video-receive|account|9|", "account:mac2", "LOG-test"
    )
    await session.close()


async def test_missing_destination_never_selects_another_camera(connection: MagicMock) -> None:
    with pytest.raises(TendStreamError, match="not listed"):
        await TendSession.open(
            TendCameraTarget(destination="absent:mac"), "token", MagicMock(), config=TEND_CONFIG
        )
    connection.command.assert_not_awaited()
    connection.aclose.assert_awaited_once()


async def test_opener_match_does_not_resolve_camera_alias(
    connection: MagicMock, transport: MagicMock
) -> None:
    fallback = AsyncMock(side_effect=AssertionError("Unexpected metadata request"))
    session = await TendSession.open(
        TendCameraTarget(opener_serial="door-1"),
        "token",
        MagicMock(),
        config=TEND_CONFIG,
        fallback_target_supplier=fallback,
    )
    assert session._transport is transport
    fallback.assert_not_awaited()
    connection.login.assert_awaited_once()
    await session.close()


async def test_missing_opener_resolves_exact_camera_on_the_same_connection(
    connection: MagicMock, transport: MagicMock
) -> None:
    async def resolve() -> TendCameraTarget:
        connection.login.assert_awaited_once()
        return TendCameraTarget(destination="alias:mac1")

    fallback = AsyncMock(side_effect=resolve)
    session = await TendSession.open(
        TendCameraTarget(opener_serial="missing"),
        "token",
        MagicMock(),
        config=TEND_CONFIG,
        fallback_target_supplier=fallback,
    )
    fallback.assert_awaited_once()
    connection.login.assert_awaited_once()
    connection.command.assert_any_await("start-video-receive|alias|9|", "alias:mac1", "LOG-test")
    assert session._transport is transport
    await session.close()


async def test_ambiguous_opener_never_resolves_an_alias(connection: MagicMock) -> None:
    connection.properties["device-info-list"] += (
        "\nalias:mac3,AES=0123456789abcdef+GSN=door-1+LIP=192.0.2.3"
    )
    fallback = AsyncMock()
    with pytest.raises(TendStreamError, match="ambiguous"):
        await TendSession.open(
            TendCameraTarget(opener_serial="door-1"),
            "token",
            MagicMock(),
            config=TEND_CONFIG,
            fallback_target_supplier=fallback,
        )
    fallback.assert_not_awaited()
    connection.command.assert_not_awaited()
    connection.aclose.assert_awaited_once()


@pytest.mark.parametrize("duplicate_alias", [False, True])
async def test_unmatched_or_ambiguous_alias_does_not_start_another_camera(
    connection: MagicMock, duplicate_alias: bool
) -> None:
    if duplicate_alias:
        connection.properties["device-info-list"] += (
            "\nalias:mac1,AES=0123456789abcdef+GSN=other+LIP=192.0.2.3"
        )
    destination = "alias:mac1" if duplicate_alias else "alias:missing"
    fallback = AsyncMock(return_value=TendCameraTarget(destination=destination))
    with pytest.raises(TendStreamError, match="ambiguous" if duplicate_alias else "not listed"):
        await TendSession.open(
            TendCameraTarget(opener_serial="missing"),
            "token",
            MagicMock(),
            config=TEND_CONFIG,
            fallback_target_supplier=fallback,
        )
    connection.command.assert_not_awaited()
    connection.aclose.assert_awaited_once()


@pytest.mark.parametrize("error", [TimeoutError(), LookupError("Camera lookup failed")])
async def test_alias_lookup_failure_releases_signaling(
    connection: MagicMock, error: LookupError | TimeoutError
) -> None:
    fallback = AsyncMock(side_effect=error)
    with pytest.raises(type(error)):
        await TendSession.open(
            TendCameraTarget(opener_serial="missing"),
            "token",
            MagicMock(),
            config=TEND_CONFIG,
            fallback_target_supplier=fallback,
        )
    connection.command.assert_not_awaited()
    connection.aclose.assert_awaited_once()


async def test_cancelled_alias_lookup_releases_signaling(connection: MagicMock) -> None:
    resolving = asyncio.Event()

    async def resolve() -> TendCameraTarget:
        resolving.set()
        await asyncio.Event().wait()
        return TendCameraTarget(destination="alias:mac1")

    opening = asyncio.create_task(
        TendSession.open(
            TendCameraTarget(opener_serial="missing"),
            "token",
            MagicMock(),
            config=TEND_CONFIG,
            fallback_target_supplier=resolve,
        )
    )
    await resolving.wait()
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    connection.command.assert_not_awaited()
    connection.aclose.assert_awaited_once()
