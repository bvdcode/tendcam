"""RTSP track negotiation and bidirectional media over a loopback connection."""

import asyncio
import struct
from unittest.mock import AsyncMock, MagicMock, patch

from tendcam.frames import RtpRecord
from tendcam.packets import RtpTrack, VideoFrame, microphone_samples, nals
from tendcam.playout import AudioFrame, AudioPlayout
from tendcam.protocol import TendCameraTarget
from tendcam.rtsp import RtspClient, RtspServer
from tendcam.session import TendSession
from tendcam.stream import TendLiveStream
from tendcam.viewer import Viewer
from tests.rtsp import RtspViewers
from tests.tend import TEND_CONFIG


def test_h264_large_nal_round_trip() -> None:
    frame = b"\0\0\1\x65" + bytes(range(256)) * 20
    packets = list(RtpTrack(2).video(VideoFrame(100, nals(frame))))
    assert len(packets) == 4
    assert all(packet[:2] == b"$\x02" for packet in packets)
    assert all(packet[8:16] == packets[0][8:16] for packet in packets)
    assert [packet[5] for packet in packets] == [96, 96, 96, 224]
    assert [packet[17] for packet in packets] == [0x85, 5, 5, 0x45]
    assert b"".join(packet[18:] for packet in packets) == frame[4:]


def test_microphone_payload_excludes_extensions_padding_and_wrong_codecs() -> None:
    header = b"\xb1\x80" + bytes(14) + b"\xbe\xde\0\x01" + bytes(4)
    assert microphone_samples(header + b"voice\0\x02") == b"voice"
    assert not microphone_samples(header[:-2])
    assert not microphone_samples(header + b"voice\xff")
    assert not microphone_samples(b"\x80\x60" + bytes(160))


async def test_rtsp_viewers_share_video_and_route_microphone_input_to_the_speaker() -> None:
    session = MagicMock(ended=False, close=AsyncMock())
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(destination="alias:camera")),
        AsyncMock(return_value="test"),
        config=TEND_CONFIG,
    )
    microphone = asyncio.Event()
    audio = session.audio
    audio.speak.side_effect = lambda *_: microphone.set()
    try:
        with patch.object(
            TendSession, "open", new_callable=AsyncMock, return_value=session
        ) as opened:
            async with RtspViewers() as clients:
                url = await stream.source_url(audio=True)
                video = await clients.play(url)
                assert b"m=audio" in video.sdp
                assert b"control:speaker" not in video.sdp
                audio.subscribe.assert_not_called()
                viewer = await clients.play(url, tracks=("video", "audio", "speaker"))
                opened.assert_awaited_once()
                assert viewer.sdp.count(b"PCMU/8000") == 2
                assert b"a=sendonly\r\na=control:speaker" in viewer.sdp
                audio.subscribe.assert_called_once()
                sink = audio.subscribe.call_args.args[0]
                sink(AudioFrame(b"camera"))
                channel, packet = await asyncio.wait_for(viewer.packet(), 1)
                assert channel == 2 and microphone_samples(packet) == b"camera"
                audio.speak.assert_not_called()
                for ch in (2, 5, 4):
                    viewer.writer.write(next(RtpTrack(ch).audio(b"visitor")))
                await asyncio.wait_for(microphone.wait(), 1)
                audio.speak.assert_called_once_with(sink, b"visitor")
                viewer.close()
                await stream.close()
                audio.unsubscribe.assert_called_once_with(sink)
                session.close.assert_awaited_once()
    finally:
        await stream.close()


async def test_plain_rtsp_client_can_receive_camera_audio() -> None:
    session = MagicMock(ended=False, close=AsyncMock())
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(destination="alias:camera")),
        AsyncMock(return_value="test"),
        config=TEND_CONFIG,
    )
    audio = session.audio
    try:
        with patch.object(
            TendSession, "open", new_callable=AsyncMock, return_value=session
        ) as opened:
            async with RtspViewers() as clients:
                viewer = await clients.play(
                    await stream.source_url(audio=True),
                    tracks=("video", "audio"),
                    backchannel=False,
                )
                assert b"a=recvonly\r\na=control:audio" in viewer.sdp
                assert b"control:speaker" not in viewer.sdp
                opened.assert_awaited_once()
                audio.subscribe.assert_called_once()
                sink = audio.subscribe.call_args.args[0]
                sink(AudioFrame(b"camera"))
                channel, packet = await asyncio.wait_for(viewer.packet(), 1)
                assert channel == 2 and microphone_samples(packet) == b"camera"
    finally:
        await stream.close()


async def test_audio_only_client_must_renew_its_session_after_play() -> None:
    reader = asyncio.StreamReader()
    writer = MagicMock(drain=AsyncMock(), wait_closed=AsyncMock())
    writer.transport.get_write_buffer_size.return_value = 65536
    writer.get_extra_info.return_value = ("127.0.0.1", 12345)
    audio = MagicMock()
    started = asyncio.Event()
    release = asyncio.Event()
    ready = asyncio.Event()

    async def play(client: RtspClient) -> None:
        started.set()
        await release.wait()
        client.start(audio)
        ready.set()
        await asyncio.Event().wait()

    server = RtspServer(play, lambda: True)
    url = f"rtsp://127.0.0.1:12345{server._path}"
    reader.feed_data(
        (
            f"DESCRIBE {url} RTSP/1.0\r\nCSeq: 1\r\n"
            "Require: www.onvif.org/ver20/backchannel\r\n\r\n"
            f"SETUP {url}/audio RTSP/1.0\r\nCSeq: 2\r\n"
            "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n"
            f"PLAY {url} RTSP/1.0\r\nCSeq: 3\r\n\r\n"
        ).encode()
    )
    with patch("tendcam.rtsp._SESSION_TIMEOUT", 0.1):
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            client = tasks.create_task(server._serve(reader, writer))
            await started.wait()
            await asyncio.sleep(0.12)
            assert not client.done()
            release.set()
            await ready.wait()
            sink = audio.subscribe.call_args.args[0]
            for seq in range(4, 8):
                await asyncio.sleep(0.04)
                assert not client.done()
                reader.feed_data(f"OPTIONS {url} RTSP/1.0\r\nCSeq: {seq}\r\n\r\n".encode())
                sink(AudioFrame(bytes(160)))
            await client
    audio.unsubscribe.assert_called_once_with(sink)
    writer.transport.abort.assert_called_once()


def test_audio_clock_advances_by_sample_count() -> None:
    track = RtpTrack(2)
    first = next(track.audio(bytes(160)))
    second = next(track.audio(bytes(160)))
    assert (
        struct.unpack_from(">I", second, 8)[0]
        == (struct.unpack_from(">I", first, 8)[0] + 160) % 2**32
    )


def test_separate_sps_pps_and_sei_share_the_picture_timestamp() -> None:
    track = RtpTrack(0)
    stream = TendLiveStream(AsyncMock(), AsyncMock(), config=TEND_CONFIG)
    viewer = Viewer()
    viewer.ready = True
    stream._viewers.add(viewer)
    units = (b"\x67s", b"\x68p", b"\x06e", b"\x65i", b"\x41p")
    with patch("tendcam.video.time") as clock:
        clock.monotonic_ns.side_effect = [1_000_000_000, 2_000_000_000]
        for nal in units:
            stream._on_frame(b"\0\0\1" + nal)
    packets: list[bytes] = []
    for _ in units:
        frame = viewer.frames.get_nowait()
        assert frame is not None
        packets.extend(track.video(frame))
    assert [struct.unpack_from(">I", p, 8)[0] for p in packets] == [90000] * 4 + [180000]
    assert [p[5] for p in packets] == [96, 96, 96, 224, 224]


def test_audio_clock_accounts_for_dropped_samples_without_skipping_sequence_numbers() -> None:
    writer = MagicMock()
    packets: list[bytes] = []
    writer.writelines.side_effect = packets.extend
    client = RtspClient(MagicMock(), writer, "/test", can_play=lambda: True)
    client._audio = RtpTrack(2)
    writer.transport.get_write_buffer_size.side_effect = [0] + [65536] * 50 + [0]
    for _ in range(52):
        client._send_audio(AudioFrame(bytes(160)))
    assert len(packets) == 2
    seq, timestamp = struct.unpack_from(">HI", packets[0], 6)
    assert struct.unpack_from(">HI", packets[1], 6) == (
        (seq + 1) % 2**16,
        (timestamp + 8160) % 2**32,
    )


async def test_lost_audio_preserves_source_interval_across_timestamp_wrap() -> None:
    writer = MagicMock()
    packets: list[bytes] = []
    ready = asyncio.Event()

    def write(chunks: list[bytes]) -> None:
        packets.extend(chunks)
        if len(packets) == 2:
            ready.set()

    writer.writelines.side_effect = write
    writer.transport.get_write_buffer_size.return_value = 0
    client = RtspClient(MagicMock(), writer, "/test", can_play=lambda: True)
    client._audio = RtpTrack(2)
    playout = AudioPlayout(client._send_audio)
    playout.receive(RtpRecord(1, 2**32 - 160, 17, bytes(160)))
    playout.receive(RtpRecord(3, 160, 17, bytes(160)))
    assert len(packets) == 1
    await asyncio.wait_for(ready.wait(), 1)
    playout.receive(RtpRecord(2, 0, 17, bytes(160)))
    stamps = [struct.unpack_from(">I", packet, 8)[0] for packet in packets]
    assert stamps == [stamps[0], (stamps[0] + 320) % 2**32]


async def test_rtsp_shutdown_releases_an_unfinished_handshake(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    from urllib.parse import urlsplit

    url = urlsplit(await live.source_url(audio=True))
    reader, writer = await asyncio.open_connection(url.hostname, url.port)
    try:
        assert live._rtsp._clients
        await asyncio.wait_for(live.close_source(audio=True), 1)
        assert not live._rtsp._clients
        assert await asyncio.wait_for(reader.read(), 1) == b""
        open_session.assert_not_awaited()
    finally:
        writer.close()
        await writer.wait_closed()
