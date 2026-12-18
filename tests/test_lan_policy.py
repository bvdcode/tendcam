"""LAN-only candidate selection and media-source isolation."""

import asyncio
import ipaddress
import socket
import struct
from unittest.mock import MagicMock, patch

import pytest

from tendcam.media import VideoTransport, _Channel
from tendcam.protocol import TendCamera, TendStreamError, VideoOffer, _sdnk

CAMERA_IP = "192.168.1.20"
BROKER = ("203.0.113.10", 30000)


def transport(lan_only: bool = True, address: str = CAMERA_IP) -> VideoTransport:
    receiver = VideoTransport(
        TendCamera("camera", "camera:mac", "0123456789abcdef", address),
        VideoOffer("broker.example", BROKER[1], "0123456789abcdef", "LOG-test"),
        lambda _: None,
        lan_only=lan_only,
    )
    receiver._relay_ip = BROKER[0]
    receiver.local_ip = "192.168.1.10"
    receiver.channels = [
        _Channel(MagicMock(spec=asyncio.DatagramTransport), 40000, False),
        _Channel(MagicMock(spec=asyncio.DatagramTransport), 40001, True),
    ]
    return receiver


def candidates(*peers: tuple[str, int]) -> bytes:
    data = bytearray(_sdnk(2, bytes(90)))
    for offset, (host, port) in zip(range(20, 108, 22), peers, strict=False):
        data[offset : offset + 4] = ipaddress.IPv4Address(host).packed
        struct.pack_into(">H", data, offset + 20, port)
    return bytes(data)


@pytest.mark.parametrize("address", ["", "8.8.8.8", "127.0.0.1", "169.254.1.1", "192.0.2.1", "::1"])
def test_lan_only_requires_authenticated_rfc1918_address(address: str) -> None:
    with pytest.raises(TendStreamError):
        transport(address=address)
    # Existing routing remains available unless LAN-only was explicitly selected.
    assert transport(False, address)._lan_only is False


def test_only_exact_camera_candidate_from_exact_broker_can_pin_peer() -> None:
    receiver = transport()
    packet = candidates(("198.51.100.1", 9000), ("192.168.1.30", 9001), (CAMERA_IP, 9002))
    for remote in [(BROKER[0], BROKER[1] + 1), ("203.0.113.11", BROKER[1]), (CAMERA_IP, 9002)]:
        receiver.on_datagram(False, packet, remote)
        assert receiver.channels[0].peer is None
    receiver.on_datagram(False, packet, BROKER)
    assert receiver.channels[0].peer == (CAMERA_IP, 9002)
    receiver.on_datagram(False, candidates((CAMERA_IP, 9999)), BROKER)
    assert receiver.channels[0].peer == (CAMERA_IP, 9002)


def test_lan_only_never_selects_public_or_other_private_candidate() -> None:
    receiver = transport()
    receiver.on_datagram(False, candidates(("198.51.100.1", 9000), ("192.168.1.30", 9001)), BROKER)
    assert receiver.channels[0].peer is None
    with patch.object(receiver._frames, "receive") as media:
        receiver.on_datagram(False, b"media packet", BROKER)
        receiver.on_datagram(False, b"media packet", ("198.51.100.1", 9000))
        media.assert_not_called()


@pytest.mark.parametrize(
    ("peers", "expected"),
    [
        ((("192.168.1.30", 9000), (CAMERA_IP, 9001)), (CAMERA_IP, 9001)),
        ((("8.8.8.8", 9000), ("192.168.1.30", 9001)), ("192.168.1.30", 9001)),
        ((("8.8.8.8", 9000), ("1.1.1.1", 9001)), ("1.1.1.1", 9001)),
        ((), None),
    ],
)
def test_default_routing_preserves_candidate_preference(
    peers: tuple[tuple[str, int], ...], expected: tuple[str, int] | None
) -> None:
    receiver = transport(False)
    receiver.on_datagram(False, candidates(*peers), BROKER)
    assert receiver.channels[0].peer == expected


def test_default_handshake_ignores_unannounced_sources() -> None:
    receiver = transport(False)
    receiver.on_datagram(False, _sdnk(5, b"\x01"), ("192.168.1.30", 9000))
    assert (receiver.channels[0].peer, receiver.channels[0].connected) == (None, False)

    receiver.on_datagram(False, candidates(("192.168.1.30", 9000)), BROKER)
    receiver.on_datagram(False, _sdnk(5, b"\x01"), ("192.168.1.30", 9000))
    assert receiver.channels[0].connected
    assert not receiver._connected.is_set()
    receiver.on_datagram(True, _sdnk(5, b"\x01"), ("192.168.1.30", 9001))
    assert receiver._connected.is_set()


def test_pin_applies_to_media_rtcp_and_handshake_packets() -> None:
    receiver = transport()
    assert receiver.media_path == "unknown"
    for channel in receiver.channels:
        channel.peer = (CAMERA_IP, 9000 + int(channel.control))
    with (
        patch.object(receiver._frames, "receive") as media,
        patch.object(receiver._receiver, "receive_control") as rtcp,
    ):
        for control in [False, True]:
            for remote in [BROKER, (CAMERA_IP, 9999), ("192.168.1.30", 9000)]:
                receiver.on_datagram(control, b"media packet", remote)
                receiver.on_datagram(control, _sdnk(5, b"\1"), remote)
            assert not receiver.channels[int(control)].connected
        media.assert_not_called()
        rtcp.assert_not_called()
        assert receiver.media_path == "unknown"
        receiver.on_datagram(False, b"media packet", (CAMERA_IP, 9000))
        receiver.on_datagram(True, b"rtcp", (CAMERA_IP, 9001))
        media.assert_called_once_with(b"media packet")
        rtcp.assert_called_once_with(b"rtcp")
        assert receiver.media_path == "lan"


async def test_camera_route_is_advertised_but_udp_channels_allow_destination_routing() -> None:
    receiver = transport()
    receiver.channels.clear()
    loop = asyncio.get_running_loop()

    async def camera_route(probe: socket.socket, destination: tuple[str, int]) -> None:
        assert destination == (CAMERA_IP, 9)
        probe.bind(("127.0.0.1", 0))

    with (
        patch.object(
            loop, "getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_DGRAM, 17, "", BROKER)]
        ),
        patch.object(loop, "sock_connect", side_effect=camera_route),
    ):
        try:
            await receiver._bind()
            assert receiver.local_ip == "127.0.0.1"
            media, control = receiver.channels
            assert media.transport.get_extra_info("sockname") == ("0.0.0.0", media.port)
            assert control.transport.get_extra_info("sockname") == ("0.0.0.0", media.port + 1)
        finally:
            receiver.close()
