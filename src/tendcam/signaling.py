"""TLS signaling and camera offers for Tend TC cameras."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from ssl import SSLContext
from uuid import uuid4

from .protocol import (
    _CXS_HEADER,
    _MAX_CXS_PACKET,
    CxsPacket,
    MediaOffer,
    TendCamera,
    TendStreamError,
    encode_cxs_packet,
    load_properties,
    store_properties,
)

_LOGGER = logging.getLogger(__name__)
_LOGIN_HOST = "server.tend-us.tendplatform.com"
_LOGIN_PORT = 5104
_COMMAND_TIMEOUT = 5


class TendSignalingTimeout(TendStreamError):
    """The camera did not reply to a signaling request in time."""


@dataclass(frozen=True, slots=True)
class TendConfig:
    """Connection settings shared by camera sessions."""

    partner_id: str
    ssl_context: SSLContext


class CxsConnection:
    """TLS signaling connection to the Tend camera broker."""

    def __init__(
        self, config: TendConfig, on_lost: Callable[[CxsConnection], None] | None = None
    ) -> None:
        self._config = config
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._options = bytes(16)
        self.properties: dict[str, str] = {}
        self._keepalive_task: asyncio.Task[None] | None = None
        self._read_task: asyncio.Task[None] | None = None
        self._replies: list[tuple[Callable[[bytes], bool], asyncio.Future[CxsPacket]]] = []
        self._on_lost = on_lost
        self._lost = False

    async def _connect(self, host: str) -> None:
        self.close_transport()
        try:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(
                    host, _LOGIN_PORT, ssl=self._config.ssl_context, server_hostname=_LOGIN_HOST
                ),
                10,
            )
        except (OSError, TimeoutError) as error:
            raise TendStreamError("Tend signaling connection failed") from error

    async def _send(self, packet: CxsPacket) -> None:
        if self._writer is None or self._lost:
            raise TendStreamError("Tend signaling is disconnected")
        self._writer.write(encode_cxs_packet(packet))
        async with asyncio.timeout(_COMMAND_TIMEOUT):
            await self._writer.drain()

    async def _next(self, wait_seconds: float | None = 10) -> tuple[CxsPacket, bytes]:
        reader = self._reader
        if reader is None:
            raise TendStreamError("Tend signaling is disconnected")
        try:
            async with asyncio.timeout(wait_seconds):
                header = await reader.readexactly(_CXS_HEADER)
                if header[0] != 0x41:
                    raise TendStreamError("Invalid Tend signaling packet")
                header_length, options_length = struct.unpack_from("<HH", header, 2)
                body_length = struct.unpack_from("<I", header, 7)[0]
                total = header_length + body_length
                if header_length < _CXS_HEADER + options_length or total > _MAX_CXS_PACKET:
                    raise TendStreamError("Invalid Tend signaling packet size")
                rest = await reader.readexactly(total - _CXS_HEADER)
        except (TimeoutError, asyncio.IncompleteReadError) as error:
            raise TendStreamError("Tend signaling timed out or closed") from error
        options = rest[:options_length]
        source = rest[options_length : header_length - _CXS_HEADER]
        body = rest[header_length - _CXS_HEADER :]
        return CxsPacket(
            struct.unpack_from("<H", header, 13)[0],
            body,
            options,
            source,
            struct.unpack_from("<H", header, 15)[0],
        ), body

    async def login(self, access_token: str) -> dict[str, str]:
        """Follow the front door redirect and authenticate with a broker."""
        source = store_properties(
            {
                "partner-id": self._config.partner_id,
                "CX_UNAME": "",
                "client_type": "Python myqcam",
                "sdk_version": "2.1.0.56",
                "CX_PASSWD": f"myQ.accessToken:{access_token}",
                "current_version": "5.243.1.73243",
                "os_name": "Python",
                "app-id": "com.chamberlain.android.liftmaster.myq",
                "os_version": "device-free",
            }
        )
        mode = store_properties({"CX_UNAME": "", "mode": "0"})
        login = CxsPacket(519, mode + mode, source=source)
        await self._connect(_LOGIN_HOST)
        await self._send(login)
        _, redirect_body = await self._next(5)
        redirect = load_properties(redirect_body)
        host = redirect.get("redirectHost")
        if host is None:
            host = next(
                (value.rsplit(":", 1)[0] for key, value in redirect.items() if key.isdecimal()),
                None,
            )
        if not host:
            raise TendStreamError("Tend did not return a camera broker")
        await self._connect(host)
        await asyncio.sleep(0.25)
        await self._send(login)
        for _ in range(5):
            response, body = await self._next(5)
            properties = load_properties(body)
            if "sid" in properties or "session-id" in properties:
                self._options = response.options
                self.properties = properties
                self._keepalive_task = asyncio.create_task(self._keepalive())
                self._read_task = asyncio.create_task(self._read_loop())
                return properties
        raise TendStreamError("Tend broker did not return a session")

    async def _keepalive(self) -> None:
        try:
            while True:
                await asyncio.sleep(20)
                await self._send(CxsPacket(526, options=self._options))
        except asyncio.CancelledError:
            pass
        except (OSError, TendStreamError):
            _LOGGER.debug("Tend camera signaling keepalive ended")

    async def _read_loop(self) -> None:
        """Own the socket after login so broker traffic never piles up unread."""
        try:
            while True:
                packet, _ = await self._next(None)
                for matches, reply in self._replies:
                    if not reply.done() and matches(packet.body):
                        reply.set_result(packet)
                        break
        except (OSError, TendStreamError):
            _LOGGER.debug("Tend camera signaling closed")
        finally:
            self._lost = True
            for _, reply in self._replies:
                if not reply.done():
                    reply.set_exception(TendStreamError("Tend signaling closed"))
            if self._on_lost is not None:
                self._on_lost(self)

    async def command(self, command: str, destination: str, correlation: str | None = None) -> str:
        """Send a command to a camera through the broker."""
        correlation = correlation or "LOG-" + uuid4().hex
        await self._send(
            CxsPacket(
                411,
                command.encode(),
                options=self._options,
                source=store_properties({"CorrelationID": correlation, "CX_DSTID": destination}),
            )
        )
        return correlation

    async def request(
        self,
        command: str,
        destination: str,
        reply_prefix: bytes,
        wait_seconds: float = 15,
        *,
        session_id: str | None = None,
    ) -> tuple[str, CxsPacket]:
        """Match the command and, for audio, the exact session field."""
        session_field = f"|{session_id}|".encode() if session_id is not None else None

        def matches(body: bytes) -> bool:
            return body.startswith(reply_prefix) and (
                session_field is None or session_field in body
            )

        reply: asyncio.Future[CxsPacket] = asyncio.get_running_loop().create_future()
        entry = (matches, reply)
        # Register before sending, so a fast reply cannot slip past the read loop.
        self._replies.append(entry)
        try:
            correlation = await self.command(command, destination)
            async with asyncio.timeout(wait_seconds):
                return correlation, await reply
        except TimeoutError as error:
            raise TendSignalingTimeout("Tend camera did not reply in time") from error
        finally:
            self._replies.remove(entry)

    async def aclose(self) -> None:
        """Close the socket and wait for background tasks to finish."""
        tasks = [task for task in (self._keepalive_task, self._read_task) if task is not None]
        writer = self._writer
        self.close()
        try:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if writer is not None:
                with contextlib.suppress(OSError, TimeoutError):
                    async with asyncio.timeout(1):
                        await writer.wait_closed()
        finally:
            if writer is not None:
                writer.transport.abort()

    def close_transport(self) -> None:
        """Stop the read loop and close the broker connection."""
        if self._writer is not None:
            self._writer.close()
        self._writer = None
        self._reader = None

    def close(self) -> None:
        """Release the broker connection and await its pending shutdown work."""
        self._on_lost = None
        for task in (self._keepalive_task, self._read_task):
            if task is not None:
                task.cancel()
        self._keepalive_task = None
        self._read_task = None
        self.close_transport()


async def request_video(connection: CxsConnection, camera: TendCamera) -> MediaOffer:
    """Ask the camera for a Tend video session."""
    correlation, response = await connection.request(
        f"require-video-send|{camera.device_id}|9|",
        camera.destination,
        b"accept-video-receive|",
    )
    return _offer(camera, correlation, response)


async def request_audio(
    connection: CxsConnection, camera: TendCamera, session_id: str
) -> MediaOffer:
    """Allocate a separate audio path over the active camera connection."""
    correlation, response = await connection.request(
        f"require-audio-send|{camera.device_id}|{session_id}|9|",
        camera.destination,
        b"accept-audio-receive|",
        session_id=session_id,
    )
    return _offer(camera, correlation, response)


def _offer(camera: TendCamera, correlation: str, response: CxsPacket) -> MediaOffer:
    match = re.search(rb"rtp://([^:/\s\x00]+):(\d+)(?![\w.+-])", response.source)
    if match is None:
        raise TendStreamError("Tend offer has no relay endpoint")
    try:
        host = match[1].decode().encode("idna").decode("ascii")
        port = int(match[2])
    except ValueError as error:
        raise TendStreamError("Invalid Tend relay endpoint") from error
    if not 1 <= port <= 65535:
        raise TendStreamError("Invalid Tend relay port")
    return MediaOffer(host, port, camera.aes_key, correlation)
