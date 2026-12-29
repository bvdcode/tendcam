"""Loopback RTSP over TCP with camera audio and an ONVIF microphone backchannel."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
import struct
from collections.abc import Callable, Coroutine
from urllib.parse import urlsplit

from .audio import TendAudio
from .packets import RtpTrack, VideoFrame, microphone_samples
from .playout import AudioFrame

_LOGGER = logging.getLogger(__name__)
# go2rtc sends OPTIONS five seconds before expiry, within its five-second read timeout.
_SESSION_TIMEOUT = 8
_BACKCHANNEL = "www.onvif.org/ver20/backchannel"
_UNAVAILABLE = "503 Service Unavailable"
_VIDEO_SDP = (
    "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=Tend\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
    "a=control:*\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
    "a=fmtp:96 packetization-mode=1\r\na=control:video\r\n"
)
_AUDIO_SDP = "m=audio 0 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\na=recvonly\r\na=control:audio\r\n"
_SPEAKER_SDP = "m=audio 0 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\na=sendonly\r\na=control:speaker\r\n"
type Playback = Callable[[RtspClient], Coroutine[object, object, None]]


class RtspClient:
    """Negotiate a viewer's tracks before acquiring a shared camera session."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        path: str,
        can_play: Callable[[], bool],
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._path = path
        self._can_play = can_play
        self._session = secrets.token_hex(8)
        self._channels: dict[str, int] = {}
        self._video: RtpTrack | None = None
        self._audio: RtpTrack | None = None
        self._backchannel = False
        self._source: TendAudio | None = None
        self._playing = False
        self._activity: asyncio.Timeout

    @property
    def wants_video(self) -> bool:
        """Return whether the client negotiated a video track."""
        return self._video is not None

    def _reply(
        self,
        seq: str,
        status: str = "200 OK",
        *,
        headers: str = "",
        body: str = "",
        setup: bool = False,
    ) -> None:
        response = f"RTSP/1.0 {status}\r\nCSeq: {seq}\r\n{headers}"
        if self._channels:
            timeout = f";timeout={_SESSION_TIMEOUT}" if setup else ""
            response += f"Session: {self._session}{timeout}\r\n"
        if body:
            response += f"Content-Type: application/sdp\r\nContent-Length: {len(body)}\r\n"
        self._writer.write(f"{response}\r\n{body}".encode("ascii"))

    def _setup(self, seq: str, track: str, transport: str) -> None:
        match = re.fullmatch(r"RTP/AVP/TCP;unicast;interleaved=(\d{1,3})-(\d{1,3})", transport)
        allowed_tracks = ("video", "audio", "speaker") if self._backchannel else ("video", "audio")
        if not match or track not in allowed_tracks:
            self._reply(seq, "461 Unsupported Transport")
            return
        channel, control = map(int, match.groups())
        if (
            track in self._channels
            or control > 255
            or control != channel + 1
            or any(abs(c - channel) < 2 for c in self._channels.values())
        ):
            self._reply(seq, "461 Unsupported Transport")
            return
        self._channels[track] = channel
        if track == "video":
            self._video = RtpTrack(channel)
        elif track == "audio":
            self._audio = RtpTrack(channel)
        self._reply(seq, headers=f"Transport: {transport}\r\n", setup=True)

    async def _message(self) -> bool:
        prefix = await self._reader.readexactly(1)
        if prefix == b"$":
            channel, size = struct.unpack(">BH", await self._reader.readexactly(3))
            packet = await self._reader.readexactly(size)
            if (
                self._source
                and channel == self._channels.get("speaker")
                and (samples := microphone_samples(packet))
            ):
                self._source.speak(self._send_audio, samples)
            return True
        raw = prefix + await self._reader.readuntil(b"\r\n\r\n")
        first, *lines = raw.decode("ascii").split("\r\n")
        method, url, version = first.split()
        headers = {k.lower(): v.strip() for k, _, v in (line.partition(":") for line in lines)}
        seq = headers.get("cseq", "")
        if (
            not seq.isdecimal()
            or version != "RTSP/1.0"
            or headers.get("content-length", "0") != "0"
        ):
            return False
        path = urlsplit(url).path.rstrip("/")
        if path != self._path and not (method == "SETUP" and path.rpartition("/")[0] == self._path):
            self._reply(seq, "404 Not Found")
            return False
        return self._handle(method, path, seq, headers)

    def _handle(self, method: str, path: str, seq: str, headers: dict[str, str]) -> bool:
        match method:
            case "OPTIONS":
                self._reply(
                    seq,
                    headers="Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN, GET_PARAMETER\r\n",
                )
            case "DESCRIBE" if not self._channels:
                if not self._can_play():
                    self._reply(seq, _UNAVAILABLE)
                    return False
                self._backchannel = _BACKCHANNEL in headers.get("require", "")
                port = self._writer.get_extra_info("sockname")[1]
                body = _VIDEO_SDP + _AUDIO_SDP
                if self._backchannel:
                    body += _SPEAKER_SDP
                self._reply(
                    seq,
                    headers=f"Content-Base: rtsp://127.0.0.1:{port}{self._path}/\r\n",
                    body=body,
                )
            case "SETUP" if not self._playing:
                self._setup(seq, path.rsplit("/", 1)[-1], headers.get("transport", ""))
            case "PLAY" if self._channels and not self._playing:
                self._play_seq = seq
                self._playing = True
            case "GET_PARAMETER":
                self._reply(seq)
            case "TEARDOWN":
                self._reply(seq)
                return False
            case _:
                self._reply(seq, "455 Method Not Valid in This State")
                return False
        return True

    async def run(self, play: Playback) -> None:
        """Stop playback on teardown, transport loss or end of camera video."""
        async with asyncio.timeout(15):
            while not self._playing:
                if not await self._message():
                    return
        try:
            async with asyncio.timeout(None) as self._activity:
                playback = asyncio.create_task(play(self))
                control = asyncio.create_task(self._control())
                done, _ = await asyncio.wait(
                    (playback, control), return_when=asyncio.FIRST_COMPLETED
                )
            for task in done:
                task.result()
        finally:
            for task in (playback, control):
                task.cancel()
            try:
                await asyncio.gather(playback, control, return_exceptions=True)
            finally:
                if self._source is not None:
                    self._source.unsubscribe(self._send_audio)

    async def _control(self) -> None:
        while await self._message():
            if self._activity.when() is not None:
                self._renew_session()
            await self._writer.drain()

    def _renew_session(self) -> None:
        self._activity.reschedule(asyncio.get_running_loop().time() + _SESSION_TIMEOUT)

    def start(self, source: TendAudio | None) -> None:
        """Acknowledge PLAY and subscribe only when audio tracks are selected."""
        self._reply(self._play_seq)
        self._renew_session()
        if source and (self._audio or "speaker" in self._channels):
            self._source = source
            source.subscribe(self._send_audio)

    def unavailable(self) -> None:
        """Reject PLAY if camera setup failed."""
        self._reply(self._play_seq, _UNAVAILABLE)

    def _send_audio(self, frame: AudioFrame) -> None:
        if self._audio is None:
            return
        self._audio.advance_audio(frame.skipped_samples)
        if self._writer.transport.get_write_buffer_size() >= 65536:
            self._audio.advance_audio(len(frame.samples))
            return
        self._writer.writelines(self._audio.audio(frame.samples))

    async def send_video(self, frame: VideoFrame) -> None:
        """Forward video while respecting TCP backpressure."""
        if self._video is not None:
            self._writer.writelines(self._video.video(frame))
            await self._writer.drain()


class RtspServer:
    """Serve one unguessable local URL and own all client tasks."""

    def __init__(self, play: Playback, can_play: Callable[[], bool]) -> None:
        self._play = play
        self._can_play = can_play
        self._path = "/" + secrets.token_urlsafe(24)
        self._server: asyncio.Server | None = None
        self._clients: dict[asyncio.Task[None], asyncio.StreamWriter] = {}

    async def url(self) -> str:
        """Bind only the IPv4 loopback interface."""
        if self._server is None:
            self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0, limit=8192)
        port = self._server.sockets[0].getsockname()[1]
        return f"rtsp://127.0.0.1:{port}{self._path}"

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._server is None:
            writer.close()
            return
        task = asyncio.create_task(self._serve(reader, writer))
        self._clients[task] = writer
        task.add_done_callback(self._clients.pop)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await RtspClient(reader, writer, self._path, self._can_play).run(self._play)
        except TimeoutError:
            writer.transport.abort()
        except (
            OSError,
            ValueError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
        ) as error:
            _LOGGER.debug("Local RTSP client disconnected: %s", type(error).__name__)
        finally:
            writer.close()
            try:
                async with asyncio.timeout(1):
                    await writer.wait_closed()
            except (OSError, TimeoutError):
                writer.transport.abort()

    async def close(self) -> None:
        """Release stalled handshakes and blocked consumers during shutdown."""
        if self._server is not None:
            server, self._server = self._server, None
            server.close()
            for task, writer in self._clients.items():
                writer.transport.abort()
                task.cancel()
            await asyncio.gather(*self._clients, return_exceptions=True)
            await server.wait_closed()
