"""Local RTSP viewer used by the camera integration tests."""

import asyncio
import struct
from contextlib import AsyncExitStack
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass
class Viewer:
    """One RTSP connection and its negotiated tracks."""

    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    status: int = 0
    sdp: bytes = b""
    sequence: int = 0
    session: bytes = b""

    async def request(self, method: str, url: str, headers: str = "") -> None:
        """Send a control request and parse its reply."""
        self.send(method, url, headers)
        await self.read_response()

    def send(self, method: str, url: str, headers: str = "") -> None:
        """Send a request without waiting for a pending PLAY to finish."""
        self.sequence += 1
        self.writer.write(
            f"{method} {url} RTSP/1.0\r\nCSeq: {self.sequence}\r\n{headers}\r\n".encode()
        )

    async def read_response(self) -> bytes:
        """Read the next control response and return its headers."""
        head = await asyncio.wait_for(self.reader.readuntil(b"\r\n\r\n"), 1)
        self.status = int(head.split()[1])
        for line in head.splitlines():
            if line.startswith(b"Content-Length:"):
                self.sdp = await self.reader.readexactly(int(line.split()[1]))
            elif line.startswith(b"Session:"):
                self.session = line.split(b":", 1)[1].strip()
        return head

    async def packet(self) -> tuple[int, bytes]:
        """Return one interleaved channel and RTP packet."""
        header = await self.reader.readexactly(4)
        marker, channel, length = struct.unpack(">BBH", header)
        assert marker == 36
        return channel, await self.reader.readexactly(length)

    async def video(self, count: int) -> list[bytes]:
        """Read a known number of small H.264 NAL units."""
        units = []
        async with asyncio.timeout(1):
            for _ in range(count):
                channel, packet = await self.packet()
                assert channel == 0 and packet[1] & 127 == 96
                units.append(packet[12:])
        return units

    def close(self) -> None:
        """Disconnect this viewer."""
        self.writer.close()


class RtspViewers(AsyncExitStack):
    """Manage separate playback connections."""

    async def play(
        self,
        url: str,
        *,
        tracks: tuple[str, ...] = ("video",),
        start: bool = True,
        backchannel: bool | None = None,
    ) -> Viewer:
        """Request only the selected tracks."""
        parts = urlsplit(url)
        url = parts._replace(fragment="").geturl()
        reader, writer = await asyncio.open_connection(parts.hostname, parts.port)
        client = Viewer(reader, writer)
        self.callback(client.close)
        headers = ""
        if backchannel is None:
            backchannel = "audio" in tracks or "speaker" in tracks
        if backchannel:
            headers = "Require: www.onvif.org/ver20/backchannel\r\n"
        await client.request("DESCRIBE", url, headers)
        if client.status != 200:
            return client
        for index, track in enumerate(tracks):
            await client.request(
                "SETUP",
                f"{url}/{track}",
                f"Transport: RTP/AVP/TCP;unicast;interleaved={index * 2}-{index * 2 + 1}\r\n",
            )
            assert client.status == 200
        if start:
            await client.request("PLAY", url)
        return client
