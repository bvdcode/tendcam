"""Broker login and command routing."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import TendConfig, TendStreamError
from tendcam.protocol import CxsPacket, encode_cxs_packet, load_properties
from tendcam.signaling import CxsConnection


async def test_login_uses_supplied_tls_context_and_partner(config: TendConfig) -> None:
    connection = CxsConnection(config)
    reader = asyncio.StreamReader()
    reader.feed_eof()
    writer = MagicMock(drain=AsyncMock(), wait_closed=AsyncMock())
    try:
        with (
            patch("asyncio.open_connection", return_value=(reader, writer)) as connect,
            patch.object(connection, "_send") as send,
            pytest.raises(TendStreamError, match="closed"),
        ):
            await connection.login("test-token")

        assert connect.await_args is not None
        assert send.await_args is not None
        assert connect.await_args.kwargs["ssl"] is config.ssl_context
        assert load_properties(send.await_args.args[0].source)["partner-id"] == config.partner_id
    finally:
        await connection.aclose()


async def test_signaling_reader_routes_replies_and_reports_loss(config: TendConfig) -> None:
    lost: list[CxsConnection] = []
    connection = CxsConnection(config, lost.append)
    reader = asyncio.StreamReader()
    reply_body = b"accept-video-receive|myqalias|9|"
    reply_packet = encode_cxs_packet(CxsPacket(411, reply_body, source=b"rtp://relay:5000"))
    connection._reader = reader
    connection._writer = MagicMock(
        drain=AsyncMock(side_effect=lambda: reader.feed_data(reply_packet))
    )
    read_task = asyncio.create_task(connection._read_loop())
    connection._read_task = read_task

    reader.feed_data(encode_cxs_packet(CxsPacket(2000, b"device-info|unrequested")))
    correlation, reply = await asyncio.wait_for(
        connection.request(
            "require-video-send|myqalias|9|", "myqalias:mac", b"accept-video-receive|"
        ),
        2,
    )
    assert correlation.startswith("LOG-")
    assert reply.source == b"rtp://relay:5000"

    reader.feed_eof()
    await asyncio.wait_for(read_task, 2)
    assert lost == [connection]
    with pytest.raises(TendStreamError):
        await connection.command("stop-video-receive|myqalias|9|", "myqalias:mac")
    connection.close()
