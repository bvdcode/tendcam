"""LAN-only candidate selection and media-source isolation."""

import asyncio
import socket
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam.media import MediaTransport, _Channel
from tendcam.protocol import MediaOffer, TendCamera, TendStreamError, _sdnk
from tests.tend import audio_packet, candidates

CAMERA_IP = "192.168.1.20"
BROKER = ("203.0.113.10", 30000)


def transport(
    lan_only: bool = True, address: str = CAMERA_IP, *, audio: bool = False
) -> MediaTransport:
    receiver = MediaTransport(
        TendCamera("camera", "camera:mac", "0123456789abcdef", address),
        MediaOffer("broker.example", BROKER[1], "0123456789abcdef", "LOG-test"),
        lambda _: None,
        lan_only=lan_only,
        audio=audio,
    )
    receiver._relay_ip = BROKER[0]
    receiver.local_ip = "192.168.1.10"
    receiver.channels = [
        _Channel(MagicMock(spec=asyncio.DatagramTransport), 40000, False),
        _Channel(MagicMock(spec=asyncio.DatagramTransport), 40001, True),
    ]
    return receiver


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
    receiver.on_datagram(False, _sdnk(5, b"\x01"), (CAMERA_IP, 9002))
    assert receiver.channels[0].connected
    receiver.on_datagram(False, candidates((CAMERA_IP, 9999)), BROKER)
    assert receiver.channels[0].peer == (CAMERA_IP, 9002)


@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("lan_only", [False, True])
def test_pending_port_replaced_before_handshake(audio: bool, control: bool, lan_only: bool) -> None:
    receiver = transport(lan_only, audio=audio)
    channel = receiver.channels[int(control)]
    old, new = (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    receiver.on_datagram(control, candidates(old), BROKER)
    receiver.on_datagram(control, candidates(new), BROKER)
    for kind in (3, 4, 5):
        receiver.on_datagram(control, _sdnk(kind, b"\x01"), old)
    assert (channel.peer, channel.connected) == (new, False)
    receiver.on_datagram(control, _sdnk(5, b"\x01"), new)
    assert (channel.peer, channel.connected) == (new, True)


@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.parametrize("lan_only", [False, True])
def test_repeated_lan_routes_during_relay_handshake(audio: bool, lan_only: bool) -> None:
    receiver = transport(lan_only, audio=audio)
    for channel in receiver.channels:
        control = channel.control
        lan = (CAMERA_IP, 9000 + int(control))
        relay = (BROKER[0], 7000 + int(control))
        receiver.on_datagram(control, candidates(lan), BROKER)
        receiver.on_datagram(control, _sdnk(4, b"\x01"), relay)
        receiver.on_datagram(control, candidates(lan), BROKER)
        receiver.on_datagram(control, _sdnk(5, b"\x01"), relay)
        if lan_only:
            assert (channel.peer, channel.connected) == (lan, False)
            receiver.on_datagram(control, _sdnk(5, b"\x01"), lan)
        else:
            assert (channel.peer, channel.connected) == (relay, True)
    assert receiver._connected.is_set()


async def test_repeated_lan_routes_do_not_interrupt_relay_audio_handover() -> None:
    receiver = transport(False, audio=True)
    lan, relay, new_relay = (CAMERA_IP, 9000), (BROKER[0], 7000), (BROKER[0], 7002)
    try:
        receiver.on_datagram(False, candidates(lan), BROKER)
        receiver.on_datagram(False, _sdnk(5, b"\x01"), relay)
        receiver.on_datagram(False, audio_packet(1), relay)
        receiver.on_datagram(False, _sdnk(4, b"\x01"), new_relay)
        receiver.on_datagram(False, candidates(lan), BROKER)
        receiver.on_datagram(False, _sdnk(5, b"\x01"), new_relay)
        assert receiver.channels[0].peer == relay
        receiver.on_datagram(False, audio_packet(2), new_relay)
        assert receiver.channels[0].peer == new_relay
    finally:
        receiver.close()


def test_pending_lan_port_disappears_without_an_eligible_replacement() -> None:
    receiver = transport(audio=True)
    channel = receiver.channels[0]
    old, other = (CAMERA_IP, 9000), ("192.168.1.30", 9010)
    receiver.on_datagram(False, candidates(old), BROKER)
    receiver.on_datagram(False, candidates(other), BROKER)
    for peer in (old, other):
        receiver.on_datagram(False, _sdnk(5, b"\x01"), peer)
    assert (channel.peer, channel.connected) == (None, False)
    receiver.on_datagram(False, candidates(old), BROKER)
    receiver.on_datagram(False, _sdnk(5, b"\x01"), old)
    assert (channel.peer, channel.connected) == (old, True)


def test_lan_only_never_selects_public_or_other_private_candidate() -> None:
    receiver = transport()
    receiver.on_datagram(False, candidates(("198.51.100.1", 9000), ("192.168.1.30", 9001)), BROKER)
    assert receiver.channels[0].peer is None
    with patch.object(receiver._frames, "receive") as media:
        receiver.on_datagram(False, b"media packet", BROKER)
        receiver.on_datagram(False, b"media packet", ("198.51.100.1", 9000))
        media.assert_not_called()


async def test_active_lan_audio_only_moves_to_broker_announced_camera_port() -> None:
    receiver = transport(audio=True)
    for control in (False, True):
        peer = (CAMERA_IP, 9000 + int(control))
        receiver.on_datagram(control, candidates(peer), BROKER)
        receiver.on_datagram(control, _sdnk(5, b"\x01"), peer)

    new = (CAMERA_IP, 9010)
    receiver.on_datagram(False, _sdnk(4, b"\x01"), new)
    receiver.on_datagram(False, candidates(new), (BROKER[0], BROKER[1] + 1))
    receiver.on_datagram(False, candidates(("192.168.1.30", 9010)), BROKER)
    channel = receiver.channels[0]
    assert (channel.peer, channel.connected) == ((CAMERA_IP, 9000), True)
    receiver.on_datagram(False, candidates(new), BROKER)
    assert (channel.peer, channel.connected) == ((CAMERA_IP, 9000), True)
    receiver.on_datagram(False, _sdnk(5, b"\x01"), new)
    receiver.on_datagram(False, audio_packet(1), new)
    assert (channel.peer, channel.connected) == (new, True)
    receiver.close()


@pytest.mark.parametrize("lan_only", [False, True])
@pytest.mark.parametrize("control", [False, True])
async def test_broker_reaffirming_active_port_cancels_pending_probe(
    lan_only: bool, control: bool
) -> None:
    receiver = transport(lan_only, audio=True)
    active, pending = (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    channel = receiver.channels[int(control)]
    try:
        receiver.on_datagram(control, candidates(active), BROKER)
        receiver.on_datagram(control, _sdnk(5, b"\x01"), active)
        receiver.on_datagram(control, candidates(pending), BROKER)
        timer = channel.reprobe
        assert timer is not None
        receiver.on_datagram(control, candidates(active), BROKER)
        receiver.on_datagram(control, _sdnk(5, b"\x01"), pending)
        assert timer.cancelled()
        assert channel.candidate is None
        assert channel.peer == active
    finally:
        receiver.close()


@pytest.mark.parametrize(
    ("lan_only", "announced"),
    [
        (False, (CAMERA_IP, 9000)),
        (True, (CAMERA_IP, 9000)),
        (True, ("198.51.100.1", 9000)),
        (False, None),
        (True, None),
    ],
)
async def test_late_audio_cannot_restore_a_withdrawn_port(
    lan_only: bool, announced: tuple[str, int] | None
) -> None:
    receiver = transport(lan_only, audio=True)
    active, pending = (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    media = MagicMock(spec=asyncio.DatagramTransport)
    receiver.channels[0].transport = media
    try:
        for peer in (active, pending):
            receiver.on_datagram(False, candidates(peer), BROKER)
            receiver.on_datagram(False, _sdnk(5, b"\x01"), peer)
        withdrawal = candidates() if announced is None else candidates(announced)
        receiver.on_datagram(False, withdrawal, BROKER)
        for kind in (3, 4, 5):
            receiver.on_datagram(False, _sdnk(kind, b"\x01"), pending)
        receiver.on_datagram(False, audio_packet(1), pending)
        assert receiver.channels[0].candidate is None
        receiver.on_datagram(False, audio_packet(2), active)
        media.sendto.reset_mock()
        receiver.send_talkback(b"speech")
        media.sendto.assert_called_once_with(b"speech", active)
        receiver.on_datagram(False, candidates(pending), BROKER)
        receiver.on_datagram(False, _sdnk(5, b"\x01"), pending)
        receiver.on_datagram(False, audio_packet(3), pending)
        receiver.send_talkback(b"resumed")
        media.sendto.assert_called_with(b"resumed", pending)
    finally:
        receiver.close()


@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.parametrize("lan_only", [False, True])
async def test_withdrawal_during_handshake_restarts_only_unconfirmed_channel(
    audio: bool, lan_only: bool
) -> None:
    receiver = transport(lan_only, audio=audio)
    active, pending, replacement = (CAMERA_IP, 9001), (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    media, control = receiver.channels
    receiver.on_datagram(True, candidates(active), BROKER)
    receiver.on_datagram(True, _sdnk(5, b"\x01"), active)
    receiver.on_datagram(False, candidates(pending), BROKER)
    receiver.on_datagram(False, candidates(), (BROKER[0], BROKER[1] + 1))
    receiver.on_datagram(False, candidates()[:-1], BROKER)
    assert (media.peer, media.connected) == (pending, False)
    receiver.on_datagram(True, candidates(), BROKER)
    receiver.on_datagram(False, candidates(), BROKER)
    for kind in (4, 5):
        receiver.on_datagram(False, _sdnk(kind, b"\x01"), pending)
    assert (media.peer, media.connected) == (None, False)
    assert control.peer == active and control.connected

    def register(packet: bytes, peer: tuple[str, int]) -> None:
        assert packet[7] == 1 and peer == BROKER
        receiver.on_datagram(False, candidates(replacement), BROKER)
        receiver.on_datagram(False, _sdnk(5, b"\x01"), replacement)

    try:
        with (
            patch.object(receiver, "_bind", new_callable=AsyncMock),
            patch.object(media.transport, "sendto", side_effect=register) as send,
            patch.object(receiver, "_ack_peer"),
        ):
            await receiver.punch(1)
            send.assert_called_once()
            assert media.peer == replacement and media.connected
    finally:
        receiver.close()


@pytest.mark.parametrize("lan_only", [False, True])
@pytest.mark.parametrize("control", [False, True])
async def test_audio_probe_stops_only_on_valid_broker_withdrawal(
    lan_only: bool, control: bool
) -> None:
    receiver = transport(lan_only, audio=True)
    active, pending = (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    channel = receiver.channels[int(control)]
    withdrawal = candidates(("198.51.100.1", 9011)) if control else candidates()
    try:
        receiver.on_datagram(control, candidates(active), BROKER)
        receiver.on_datagram(control, _sdnk(5, b"\x01"), active)
        receiver.on_datagram(control, candidates(pending), BROKER)
        timer = channel.reprobe
        assert timer is not None
        receiver.on_datagram(control, withdrawal, (BROKER[0], BROKER[1] + 1))
        receiver.on_datagram(control, withdrawal[:-1], BROKER)
        receiver.on_datagram(control, withdrawal[:16] + bytes(94), BROKER)
        assert not timer.cancelled()
        receiver.on_datagram(control, withdrawal, BROKER)
        assert timer.cancelled()
        receiver.on_datagram(control, _sdnk(5, b"\x01"), pending)
        assert channel.peer == active
        receiver.on_datagram(control, candidates(pending), BROKER)
        assert channel.candidate is not None and channel.candidate.peer == pending
    finally:
        receiver.close()


@pytest.mark.parametrize("lan_only", [False, True])
async def test_audio_prefers_active_port_until_it_leaves_the_broker_list(lan_only: bool) -> None:
    receiver = transport(lan_only, audio=True)
    active, new = (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    channel = receiver.channels[0]
    try:
        receiver.on_datagram(False, candidates(active), BROKER)
        receiver.on_datagram(False, _sdnk(5, b"\x01"), active)
        receiver.on_datagram(False, audio_packet(1), active)
        with patch.object(receiver, "_probe") as probe:
            receiver.on_datagram(False, candidates(new, active), BROKER)
            receiver.on_datagram(False, _sdnk(4, b"\x01"), new)
            receiver.on_datagram(False, candidates(active), BROKER)
            receiver.on_datagram(False, _sdnk(4, b"\x01"), new)
            receiver.on_datagram(False, _sdnk(5, b"\x01"), new)
            receiver.on_datagram(False, audio_packet(2), new)
            assert channel.peer == active
            probe.assert_not_called()
            receiver.on_datagram(False, candidates(new), BROKER)
            receiver.on_datagram(False, candidates(new), BROKER)
            probe.assert_called_once_with(channel, new, 0)
        receiver.on_datagram(False, _sdnk(5, b"\x01"), new)
        assert channel.peer == active
        receiver.on_datagram(False, audio_packet(2), new)
        assert channel.peer == new
    finally:
        receiver.close()


@pytest.mark.parametrize("lan_only", [True, False])
@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("signal", ["announcement", "probe"])
async def test_audio_port_change_can_retry_after_three_lost_probes(
    lan_only: bool, control: bool, signal: str
) -> None:
    receiver = transport(lan_only, audio=True)
    old, new = (CAMERA_IP, 9000), (CAMERA_IP, 9010)
    channel = receiver.channels[int(control)]
    receiver.on_datagram(control, candidates(old), BROKER)
    receiver.on_datagram(control, _sdnk(5, b"\x01"), old)
    loop = asyncio.get_running_loop()

    def repeat() -> None:
        if signal == "announcement":
            receiver.on_datagram(control, candidates(new), BROKER)
        else:
            receiver.on_datagram(control, _sdnk(4, b"\x01"), new)

    with (
        patch.object(receiver, "_probe") as probe,
        patch.object(loop, "time", return_value=100.0) as clock,
        patch.object(loop, "call_later") as schedule,
    ):
        receiver.on_datagram(control, candidates(new), BROKER)
        for _ in range(2):
            _, callback, *args = schedule.call_args.args
            callback(*args)
        repeat()
        assert probe.call_count == 3
        clock.return_value += 1
        assert schedule.call_count == 2
        repeat()
        repeat()
        assert probe.call_count == 4
        assert channel.peer == old
        receiver.on_datagram(control, _sdnk(5, b"\x01"), new)
        if not control:
            assert channel.peer == old
            receiver.on_datagram(False, audio_packet(1), new)
        assert channel.peer == new
    receiver.close()


@pytest.mark.parametrize(
    ("lan_only", "host"), [(True, CAMERA_IP), (False, CAMERA_IP), (False, BROKER[0])]
)
async def test_audio_reports_follow_the_confirmed_control_port(lan_only: bool, host: str) -> None:
    receiver = transport(lan_only, audio=True)
    control = MagicMock(spec=asyncio.DatagramTransport)
    receiver.channels[1].transport = control
    old_control = (CAMERA_IP, 9001)
    new_media, new_control = (host, 9010), (host, 9023)
    ack = _sdnk(5, b"\x01")
    try:
        for channel in receiver.channels:
            peer = (CAMERA_IP, 9000 + int(channel.control))
            receiver.on_datagram(channel.control, candidates(peer), BROKER)
            receiver.on_datagram(channel.control, ack, peer)
        receiver.on_datagram(True, candidates(new_control), (BROKER[0], BROKER[1] + 1))
        receiver.on_datagram(True, ack, new_control)
        assert receiver.channels[1].peer == old_control
        receiver.on_datagram(True, candidates(new_control), BROKER)
        control.sendto.assert_any_call(_sdnk(4, b"\x01"), new_control)
        receiver.on_datagram(False, candidates(new_media), BROKER)
        receiver.on_datagram(False, ack, new_media)
        receiver.on_datagram(False, audio_packet(1), new_media)
        receiver.on_datagram(True, ack, new_media)
        assert receiver.channels[0].peer == new_media
        assert receiver.channels[1].peer == old_control
        with patch.object(receiver._receiver, "receive_control") as receive:
            receiver.on_datagram(True, b"unconfirmed", new_control)
            receive.assert_not_called()
        receiver.on_datagram(True, ack, new_control)
        assert receiver.channels[1].peer == new_control
        receiver.on_datagram(True, _sdnk(4, b"\x01"), old_control)
        receiver.on_datagram(True, ack, old_control)
        assert receiver.channels[1].peer == new_control
        control.sendto.reset_mock()
        with patch("asyncio.sleep", AsyncMock(side_effect=[None, asyncio.CancelledError])):
            await receiver._report_loop()
        control.sendto.assert_called_once()
        assert control.sendto.call_args.args[1] == new_control
    finally:
        receiver.close()
    control.sendto.assert_called_with(receiver._receiver.goodbye(), new_control)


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

    # Stand in for a camera-facing interface without requiring a second NIC on CI.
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
