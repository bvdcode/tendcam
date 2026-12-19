"""UDP connection setup, peer selection and media routing for Tend streams."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
import secrets
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

from .frames import RtpRecord, TendFrameAssembler
from .protocol import (
    _SDNK_MAGIC,
    MediaOffer,
    TendCamera,
    TendStreamError,
    _media_id,
    _sdnk,
    parse_peer_packet,
    register_packet,
)
from .rtp import VIDEO_CLOCK_RATE, RtpReceiver

_LOGGER = logging.getLogger(__name__)
_REPORT_INTERVAL = 2.0
_PROBE_INTERVAL = 0.1
_PROBE_COUNT = 3
_PROBE_RETRY_DELAY = 1.0
_LAN_NETWORKS = tuple(
    ipaddress.IPv4Network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


class TendUdpTimeout(TendStreamError):
    """The camera did not complete the UDP handshake in time."""


def _camera_lan_ip(value: str) -> str:
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as error:
        raise TendStreamError("Camera has no valid LAN IPv4 address") from error
    if not any(address in network for network in _LAN_NETWORKS):
        raise TendStreamError("Camera address is not RFC1918 LAN IPv4")
    return str(address)


@dataclass(slots=True)
class _Channel:
    transport: asyncio.DatagramTransport
    port: int
    control: bool
    peer: tuple[str, int] | None = None
    connected: bool = False
    announced: tuple[str, int] | None = None
    candidate: _AudioCandidate | None = None
    reprobe: asyncio.TimerHandle | None = None
    routes: set[tuple[str, int]] = field(default_factory=set)
    withdrawn: set[tuple[str, int]] = field(default_factory=set)

    def update_routes(self, peers: list[tuple[str, int]]) -> None:
        """Keep late handshake packets from restoring withdrawn routes."""
        current = set(peers)
        self.withdrawn.update(self.routes - current)
        self.withdrawn.difference_update(current)
        self.routes = current
        if self.candidate is not None and self.candidate.peer in self.withdrawn:
            self.discard_candidate()
        if not peers:
            self.announced = None
        if not self.connected and self.peer in self.withdrawn:
            self.peer = None

    def cancel_reprobe(self) -> None:
        if self.reprobe is not None:
            self.reprobe.cancel()
            self.reprobe = None

    def discard_candidate(self) -> None:
        """Stop probing a withdrawn route and discard any partial audio."""
        self.cancel_reprobe()
        self.candidate = None


@dataclass(slots=True)
class _AudioCandidate:
    peer: tuple[str, int]
    frames: TendFrameAssembler | None = None
    retry_at: float = 0.0


class _DatagramHandler(asyncio.DatagramProtocol):
    def __init__(self, owner: MediaTransport, control: bool) -> None:
        self.owner = owner
        self.control = control

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self.owner.on_datagram(self.control, data, addr)

    def error_received(self, exc: Exception) -> None:
        _LOGGER.debug("Tend UDP error: %s", type(exc).__name__)


class MediaTransport:
    """Own UDP channels, select peers and route media and control packets."""

    def __init__(
        self,
        camera: TendCamera,
        offer: MediaOffer,
        on_frame: Callable[[RtpRecord | None], None],
        *,
        lan_only: bool = False,
        audio: bool = False,
    ) -> None:
        self.camera = camera
        self._lan_only = lan_only
        self._lan_ip = _camera_lan_ip(camera.local_ip) if lan_only else ""
        self.offer = offer
        self.channels: list[_Channel] = []
        self.local_ip = ""
        self._relay_ip = ""
        self._last_media_peer: tuple[str, int] | None = None
        self.media_path = "unknown"
        self._camera_ips = {camera.local_ip} if camera.local_ip else set[str]()
        self._connected = asyncio.Event()
        self._report_task: asyncio.Task[None] | None = None
        self._kind = b"A" if audio else b"V"
        self.ssrc = secrets.randbits(32)
        self._receiver = RtpReceiver(self.ssrc, clock_rate=8000 if audio else VIDEO_CLOCK_RATE)
        self._on_frame = on_frame
        self._frames = TendFrameAssembler(
            offer.aes_key,
            self._on_audio if audio else on_frame,
            self._receiver.observe,
            audio=audio,
        )

    async def _bind(self) -> None:
        loop = asyncio.get_running_loop()
        addresses = await loop.getaddrinfo(
            self.offer.relay_host,
            self.offer.relay_port,
            family=socket.AF_INET,
            type=socket.SOCK_DGRAM,
        )
        relay_ip = str(addresses[0][4][0])
        self._relay_ip = relay_ip
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.setblocking(False)
            await loop.sock_connect(probe, (self._lan_ip if self._lan_only else relay_ip, 9))
            self.local_ip = probe.getsockname()[0]
        finally:
            probe.close()
        if self._lan_only and self.local_ip == self._lan_ip:
            raise TendStreamError("Camera LAN address points to this host")
        # A channel registers with the broker and exchanges media with the camera.
        # Wildcard binding lets the kernel choose a source address for each destination.
        for _ in range(100):
            media = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                media.bind(("0.0.0.0", 0))
                media_port = media.getsockname()[1]
                if media_port == 65535:
                    media.close()
                    control.close()
                    continue
                control.bind(("0.0.0.0", media_port + 1))
                for sock, is_control in ((media, False), (control, True)):

                    def protocol_factory(control_channel: bool = is_control) -> _DatagramHandler:
                        return _DatagramHandler(self, control_channel)

                    transport, _ = await loop.create_datagram_endpoint(protocol_factory, sock=sock)
                    self.channels.append(_Channel(transport, sock.getsockname()[1], is_control))
                return
            except (OSError, asyncio.CancelledError) as error:
                for channel in self.channels:
                    channel.transport.close()
                self.channels.clear()
                media.close()
                control.close()
                if isinstance(error, asyncio.CancelledError):
                    raise
        raise TendStreamError("Could not allocate Tend UDP ports")

    def _send(self, channel: _Channel, data: bytes, peer: tuple[str, int]) -> None:
        channel.transport.sendto(data, peer)

    def _probe(self, channel: _Channel, peer: tuple[str, int], sequence: int) -> None:
        media_id = _media_id(self.camera.device_id, self._kind)
        self._send(channel, _sdnk(3, bytes((1, sequence)) + media_id + media_id), peer)
        self._send(channel, _sdnk(4, b"\x01"), peer)

    def _probe_new_peer(self, channel: _Channel, sequence: int = 0) -> None:
        channel.reprobe = None
        candidate = channel.candidate
        if candidate is None:
            return
        loop = asyncio.get_running_loop()
        self._probe(channel, candidate.peer, sequence)
        if sequence + 1 < _PROBE_COUNT:
            channel.reprobe = loop.call_later(
                _PROBE_INTERVAL, self._probe_new_peer, channel, sequence + 1
            )
        else:
            candidate.retry_at = loop.time() + _PROBE_RETRY_DELAY

    async def punch(self, wait_seconds: float = 8) -> None:
        """Establish media and control UDP paths to the camera."""
        await self._bind()
        relay = (self._relay_ip, self.offer.relay_port)

        async def drive() -> None:
            sequence = 0
            while not self._connected.is_set():
                for channel in self.channels:
                    if channel.peer is None:
                        self._send(
                            channel,
                            register_packet(
                                self.camera.device_id,
                                self.local_ip,
                                channel.port,
                                channel.control,
                                self._kind,
                            ),
                            relay,
                        )
                    elif not channel.connected:
                        self._probe(channel, channel.peer, sequence)
                sequence = min(sequence + 1, _PROBE_COUNT - 1)
                await asyncio.sleep(_PROBE_INTERVAL)

        driver = asyncio.create_task(drive())
        try:
            await asyncio.wait_for(self._connected.wait(), wait_seconds)
        except TimeoutError as error:
            raise TendUdpTimeout("Tend UDP connection timed out") from error
        finally:
            if driver.cancel():
                await asyncio.gather(driver, return_exceptions=True)
            else:
                driver.result()
        self._report_task = asyncio.create_task(self._report_loop())

    def on_datagram(self, control: bool, data: bytes, remote: tuple[str, int]) -> None:
        """Dispatch packets after applying the active peer-selection policy."""
        if len(self.channels) < 2:
            return
        channel = self.channels[int(control)]
        setup = data[:4] == _SDNK_MAGIC and len(data) >= 20
        if setup and data[7] == 2:
            self._announce_peer(channel, data, remote)
            return
        if not self._accept_remote(channel, remote, setup=setup):
            return
        if setup:
            self._handle_setup(channel, data, remote)
        elif control:
            self._receiver.receive_control(data)
        elif self._kind == b"A":
            self._receive_audio(channel, data, remote)
        elif len(data) >= 8:
            self._record_sender(remote)
            self._frames.receive(data)

    def _receive_audio(self, channel: _Channel, data: bytes, remote: tuple[str, int]) -> None:
        if channel.connected and remote == channel.peer:
            self._frames.receive(data)
            return
        candidate = channel.candidate
        if candidate and remote == candidate.peer and candidate.frames is not None:
            candidate.frames.receive(data)

    def _record_sender(self, peer: tuple[str, int]) -> None:
        if self._last_media_peer != peer:
            self._last_media_peer = peer
            self.media_path = self._media_path(peer[0])

    def _on_audio(self, record: RtpRecord) -> None:
        peer = self.channels[0].peer
        if peer is not None:
            self._record_sender(peer)
            self._on_frame(record)

    def _activate_audio(self, record: RtpRecord) -> None:
        channel = self.channels[0]
        candidate = channel.candidate
        if candidate is None:
            return
        channel.candidate = None
        self._frames.reset()
        self._last_media_peer = None
        self._on_frame(None)
        channel.peer = candidate.peer
        self._on_audio(record)

    def _set_peer(self, channel: _Channel, peer: tuple[str, int]) -> None:
        if channel.peer == peer:
            return
        if not self._can_rebind_audio(channel):
            channel.peer = peer
            return
        candidate = channel.candidate
        if (
            candidate
            and candidate.peer == peer
            and (
                candidate.frames is not None
                or channel.reprobe is not None
                or asyncio.get_running_loop().time() < candidate.retry_at
            )
        ):
            return
        channel.cancel_reprobe()
        channel.candidate = _AudioCandidate(peer)
        self._probe_new_peer(channel)

    def _accept_remote(self, channel: _Channel, remote: tuple[str, int], *, setup: bool) -> bool:
        if remote != channel.peer:
            if remote in channel.withdrawn:
                return False
            if self._can_rebind_audio(channel):
                if channel.control and not setup:
                    return False
                if channel.peer in channel.routes and remote in channel.routes:
                    return False
        if self._lan_only and remote != channel.peer:
            return (
                (setup or not channel.control)
                and channel.candidate is not None
                and remote == channel.candidate.peer
            )
        return remote[0] == self._relay_ip or remote[0] in self._camera_ips

    def _select_lan_peer(
        self, channel: _Channel, peers: list[tuple[str, int]], remote: tuple[str, int]
    ) -> None:
        if channel.peer is not None and not self._can_rebind_audio(channel):
            return
        peer = next((item for item in peers if item[0] == self._lan_ip), None)
        if peer is None or channel.peer in peers:
            channel.discard_candidate()
        else:
            self._set_peer(channel, peer)
            self._ack_peer(channel, remote)

    def _ack_peer(self, channel: _Channel, relay: tuple[str, int]) -> None:
        media_id = _media_id(self.camera.device_id, self._kind)
        self._send(
            channel,
            _sdnk(100, bytes((1, int(channel.control))) + self._kind + media_id + media_id),
            relay,
        )

    def _select_announced_peer(self, peers: list[tuple[str, int]]) -> tuple[str, int]:
        self._camera_ips.update(address for address, _ in peers)
        private = [
            peer
            for peer in peers
            if ipaddress.ip_address(peer[0]).is_private and peer[0] != self.local_ip
        ]
        return (
            next((peer for peer in peers if peer[0] == self.camera.local_ip), None)
            or (private[0] if private else None)
            or peers[-1]
        )

    def _can_rebind_audio(self, channel: _Channel) -> bool:
        return self._kind == b"A" and channel.connected

    def _confirm_peer(self, channel: _Channel, remote: tuple[str, int]) -> None:
        if self._can_rebind_audio(channel):
            candidate = channel.candidate
            if not candidate or remote != candidate.peer or candidate.frames is not None:
                return
            channel.cancel_reprobe()
            if channel.control:
                channel.peer = remote
                channel.candidate = None
                return
            candidate.frames = TendFrameAssembler(
                self.offer.aes_key, self._activate_audio, self._receiver.observe, audio=True
            )
            return
        self._set_peer(channel, remote)
        channel.connected = True
        if all(item.connected for item in self.channels):
            self._connected.set()

    def _announce_peer(self, channel: _Channel, data: bytes, remote: tuple[str, int]) -> None:
        if remote[0] != self._relay_ip:
            return
        peers = parse_peer_packet(data)
        if (not peers or self._lan_only or self._can_rebind_audio(channel)) and (
            remote[1] != self.offer.relay_port
            or len(data) != 110
            or data[:7] != _SDNK_MAGIC + b"\x01\x00\x00"
            or struct.unpack_from(">I", data, 16)[0] != 90
        ):
            return
        channel.update_routes(peers)
        if not peers:
            return
        if self._lan_only:
            self._select_lan_peer(channel, peers, remote)
            return
        peer = self._select_announced_peer(peers)
        if self._can_rebind_audio(channel) and channel.peer is not None and channel.peer in peers:
            channel.discard_candidate()
            peer = channel.peer
        pending = channel.candidate is not None and channel.candidate.peer == peer
        if not self._can_rebind_audio(channel) or peer != channel.announced or pending:
            self._set_peer(channel, peer)
        channel.announced = peer
        self._ack_peer(channel, (self._relay_ip, self.offer.relay_port))

    def _handle_setup(self, channel: _Channel, data: bytes, remote: tuple[str, int]) -> None:
        match data[7]:
            case 3:
                self._set_peer(channel, remote)
                media_id = _media_id(self.camera.device_id, self._kind)
                for sequence in range(_PROBE_COUNT):
                    self._send(
                        channel, _sdnk(3, bytes((1, sequence)) + media_id + media_id), remote
                    )
            case 4:
                self._set_peer(channel, remote)
                self._send(channel, _sdnk(5, data[20:21] or b"\x01"), remote)
            case 5:
                self._confirm_peer(channel, remote)

    def _media_path(self, host: str) -> str:
        """Classify the observed media sender using authenticated camera metadata."""
        if host == self._relay_ip:
            return "cloud_relay"
        if host == self.camera.local_ip:
            address = ipaddress.ip_address(host)
            if any(address in network for network in _LAN_NETWORKS):
                return "lan"
        return "p2p"

    def send_talkback(self, packet: bytes) -> None:
        """Return microphone audio over the negotiated audio transport."""
        if not self.channels or self._kind != b"A":
            return
        channel = self.channels[0]
        peer = channel.peer
        if channel.connected and peer is not None and peer == self._last_media_peer:
            self._send(channel, packet, peer)

    async def _report_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(_REPORT_INTERVAL)
                report = self._receiver.report()
                if report is not None and self.channels[1].peer is not None:
                    self._send(self.channels[1], report, self.channels[1].peer)
        except asyncio.CancelledError:
            pass

    def close(self) -> None:
        """Stop receiver reports and release every allocated UDP channel."""
        if self._report_task is not None:
            self._report_task.cancel()
            self._report_task = None
        if len(self.channels) == 2 and self.channels[1].peer is not None:
            bye = self._receiver.goodbye()
            with contextlib.suppress(OSError):
                self._send(self.channels[1], bye, self.channels[1].peer)
                self._send(self.channels[1], bye, self.channels[1].peer)
        for channel in self.channels:
            channel.discard_candidate()
            channel.transport.close()
        self.channels.clear()
