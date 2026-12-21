"""Tend audio framing, sharing and speaker routing."""

import asyncio
import struct
import time
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.padding import PKCS7

from tendcam.audio import Talkback, TendAudio
from tendcam.frames import RtpRecord
from tendcam.media import MediaTransport, _Channel
from tendcam.packets import RtpTrack, microphone_samples
from tendcam.playout import AudioFrame, AudioPlayout
from tendcam.protocol import (
    CxsPacket,
    MediaOffer,
    TendCamera,
    TendStreamError,
    _sdnk,
    decode_audio_payload,
    encode_cxs_packet,
    register_packet,
)
from tendcam.signaling import CxsConnection, TendSignalingTimeout, request_audio
from tendcam.stream import TendLiveStream
from tests.rtsp import RtspViewers
from tests.tend import TEND_CONFIG, audio_packet, candidates

CAMERA = TendCamera("alias", "alias:camera", "0123456789abcdef", "192.168.1.27")
SAMPLES = bytes(range(160))


def test_audio_broker_registration_and_encrypted_samples() -> None:
    registration = register_packet("alias", "192.168.1.12", 4000, False, b"A")
    assert registration[24:25] == b"A"
    assert registration.count(b"A_alias") == 2
    record = struct.pack("<II", 164, 0) + SAMPLES
    iv = bytes(range(16))
    padder = PKCS7(128).padder()
    padded = padder.update(record) + padder.finalize()
    encryptor = Cipher(algorithms.AES(CAMERA.aes_key.encode()), modes.CBC(iv)).encryptor()
    body = b"\x22\0\0\0" + iv + encryptor.update(padded) + encryptor.finalize()
    packet = b"wa" + struct.pack("<I", len(body)) + body
    assert decode_audio_payload(packet, CAMERA.aes_key) == [SAMPLES]
    assert not decode_audio_payload(packet, "missing")
    assert not decode_audio_payload(packet[:-1], CAMERA.aes_key)
    assert not decode_audio_payload(packet[:6] + b"\x24" + packet[7:], CAMERA.aes_key)
    assert not decode_audio_payload(b"w1" + packet[2:], CAMERA.aes_key)


@pytest.mark.parametrize(
    ("host", "lan_only", "expected"),
    [
        (CAMERA.local_ip, False, True),
        (CAMERA.local_ip, True, True),
        ("198.51.100.2", False, True),
        ("198.51.100.2", True, False),
        ("203.0.113.3", False, True),
        ("203.0.113.3", True, False),
    ],
)
def test_speaker_uses_established_audio_path(host: str, lan_only: bool, expected: bool) -> None:
    transport = MediaTransport(
        CAMERA,
        MediaOffer("relay.example", 30000, CAMERA.aes_key, "id"),
        MagicMock(),
        audio=True,
        lan_only=lan_only,
    )
    transport._relay_ip = "198.51.100.2"
    transport._camera_ips.add("203.0.113.3")
    media = MagicMock()
    channel = _Channel(media, 5000, False)
    transport.channels = [channel, _Channel(MagicMock(), 5001, True)]
    peer = (host, 6000)
    if lan_only:
        channel.peer = (CAMERA.local_ip, 6000)
    transport.on_datagram(False, _sdnk(5, b"\x01"), peer)
    transport.send_talkback(SAMPLES)
    media.sendto.assert_not_called()
    transport.on_datagram(False, bytes(8), peer)
    transport.send_talkback(SAMPLES)
    media.sendto.assert_not_called()
    transport.on_datagram(False, audio_packet(1), peer)
    transport.on_datagram(False, audio_packet(2), peer)
    transport.send_talkback(SAMPLES)
    if expected:
        media.sendto.assert_called_once_with(SAMPLES, peer)
    else:
        media.sendto.assert_not_called()


async def test_audio_shared_with_one_speaker_and_stopped_once() -> None:
    connection = MagicMock()
    connection.request = AsyncMock(return_value=("id", CxsPacket(411, source=b"rtp://relay:1234")))
    started = asyncio.Event()
    connection.command = AsyncMock(side_effect=lambda *_: started.set())
    audio = TendAudio(connection, CAMERA, lan_only=False)
    first, second = MagicMock(), MagicMock()
    with patch("tendcam.audio.MediaTransport") as factory:
        transport = factory.return_value
        transport.camera = CAMERA
        transport.ssrc = 17
        transport.media_path = "cloud_relay"
        transport.punch = AsyncMock()
        audio.subscribe(first)
        audio.subscribe(second)
        await asyncio.wait_for(started.wait(), 1)
        assert factory.call_args.kwargs == {"audio": True, "lan_only": False}
        connection.request.assert_awaited_once()
        command, destination, reply = connection.request.await_args.args
        assert destination == CAMERA.destination
        assert reply == b"accept-audio-receive|"
        session_id = command.split("|")[2]
        assert command == f"require-audio-send|alias|{session_id}|9|"
        connection.command.assert_awaited_once_with(
            f"start-audio-receive|alias|{session_id}|9|", destination, "id"
        )
        audio.speak(first, SAMPLES)
        factory.call_args.args[2](RtpRecord(1, 160, 17, SAMPLES))
        first.assert_called_once_with(AudioFrame(SAMPLES))
        second.assert_called_once_with(AudioFrame(SAMPLES))
        transport.send_talkback.assert_not_called()
        spoken = asyncio.Event()

        def sent(packet: bytes) -> None:
            if packet.endswith(SAMPLES + bytes(4)):
                spoken.set()

        transport.send_talkback.side_effect = sent
        audio.speak(first, SAMPLES)
        audio.speak(second, bytes(160))
        await asyncio.wait_for(spoken.wait(), 1)
        packets = [call.args[0] for call in transport.send_talkback.call_args_list]
        assert [packet[25] for packet in packets] == [7, 9, 7, 9, 7, 9, 9]
        assert packets[-1].endswith(SAMPLES + bytes(4))
        assert packets[-1][20:24] == b"SDNK"
        assert struct.unpack_from(">H", packets[-1], 10)[0] == 6
        audio.unsubscribe(first)
        transport.close.assert_not_called()
        audio.unsubscribe(second)
        await audio.close()
        transport.close.assert_called_once()
        assert connection.command.await_count == 2
        connection.command.assert_awaited_with(
            f"stop-audio-receive|alias|{session_id}|9|", destination, "id"
        )


async def test_talkback_preserves_speech_when_each_timer_fires_one_millisecond_late() -> None:
    transport = MagicMock(camera=CAMERA, ssrc=17)
    speaker = Talkback(transport)
    loop = asyncio.get_running_loop()
    frames = [struct.pack("<H", i) * 80 for i in range(600)]
    with (
        patch.object(loop, "time", return_value=0.0) as clock,
        patch.object(loop, "call_at") as timer,
    ):
        for i, frame in enumerate(frames):
            now = i * 0.020
            if timer.called:
                deadline, callback, *args = timer.call_args.args
                if deadline + 0.001 <= now:
                    clock.return_value = deadline + 0.001
                    callback(*args)
            clock.return_value = now
            speaker.write(frame)
        while speaker._timer is not None:
            assert timer.call_count <= len(frames) + 6
            deadline, callback, *args = timer.call_args.args
            clock.return_value = deadline + 0.001
            callback(*args)
    packets = transport.send_talkback.call_args_list[6:]
    assert len(packets) == len(frames)
    assert [call.args[0][-164:-4] for call in packets] == frames
    assert clock.return_value == pytest.approx(606 * 0.020 + 0.001)


async def test_talkback_resumes_at_normal_speed_after_a_stall() -> None:
    transport = MagicMock(camera=CAMERA, ssrc=17)
    speaker = Talkback(transport)
    loop = asyncio.get_running_loop()
    with (
        patch.object(loop, "time", return_value=0.0) as clock,
        patch.object(loop, "call_at") as timer,
    ):
        speaker.write(SAMPLES)
        _, callback, *args = timer.call_args.args
        clock.return_value = 0.5
        callback(*args)
        assert timer.call_args.args[0] == pytest.approx(0.52)
        assert transport.send_talkback.call_count == 2
        speaker.close()


@pytest.mark.parametrize("failure", ["network", "timeout"])
async def test_listeners_share_one_audio_retry_after_udp_failure(failure: str) -> None:
    connection = MagicMock()
    connection.request = AsyncMock(return_value=("id", CxsPacket(411, source=b"rtp://relay:1234")))
    stopped, started = asyncio.Event(), asyncio.Event()

    def command(message: str, *_: str) -> None:
        if message.startswith("start-audio-receive|"):
            started.set()
        else:
            stopped.set()

    async def bind(transport: MediaTransport) -> None:
        if connection.request.await_count == 1:
            if failure == "network":
                raise OSError
            transport._connected = MagicMock(
                wait=AsyncMock(side_effect=TimeoutError), is_set=MagicMock(return_value=False)
            )
        else:
            transport._connected.set()

    connection.command = AsyncMock(side_effect=command)
    audio = TendAudio(connection, CAMERA, lan_only=False)
    first, second = MagicMock(), MagicMock()
    with (
        patch.object(MediaTransport, "_bind", bind),
        patch("tendcam.audio._RETRY_DELAY", 0.01),
    ):
        try:
            audio.subscribe(first)
            await asyncio.wait_for(stopped.wait(), 1)
            audio.subscribe(second)
            await asyncio.wait_for(started.wait(), 1)
            audio._receive(RtpRecord(1, 160, 17, SAMPLES))
            first.assert_called_once_with(AudioFrame(SAMPLES))
            second.assert_called_once_with(AudioFrame(SAMPLES))
            requests = connection.request.await_args_list
            assert len(requests) == 2
            assert requests[0].kwargs["session_id"] != requests[1].kwargs["session_id"]
        finally:
            await audio.close()


@pytest.mark.parametrize("initial_audio", [False, True])
async def test_audio_recovery_rearms_one_retry_after_playback_resumes(initial_audio: bool) -> None:
    connection = MagicMock()
    connection.request = AsyncMock(return_value=("id", CxsPacket(411, source=b"rtp://relay:1234")))
    started = asyncio.Event()

    def command(message: str, *_: str) -> None:
        if message.startswith("start-audio-receive|"):
            started.set()

    connection.command = AsyncMock(side_effect=command)
    audio = TendAudio(connection, CAMERA, lan_only=False)
    first, second = MagicMock(), MagicMock()
    with (
        patch("tendcam.audio.MediaTransport", autospec=True) as factory,
        patch("tendcam.audio._RECEIVE_TIMEOUT", 0.05),
        patch("tendcam.audio._RETRY_DELAY", 0),
    ):
        transport = factory.return_value
        transport.camera = CAMERA
        transport.ssrc = 17
        transport.media_path = "lan"
        try:
            audio.subscribe(first)
            audio.subscribe(second)
            await asyncio.wait_for(started.wait(), 1)
            started.clear()
            if initial_audio:
                audio._receive(RtpRecord(1, 160, 17, SAMPLES))
                audio.speak(first, SAMPLES)
                assert audio._talkback is not None
            for attempt, samples in enumerate((bytes(160), SAMPLES), start=1):
                await asyncio.wait_for(started.wait(), 1)
                started.clear()
                assert transport.close.call_count == attempt
                assert audio._talkback is None
                audio.speak(first, SAMPLES)
                assert audio._talkback is None
                audio._receive(RtpRecord(1, 160, 17, samples))
                for sink in (first, second):
                    sink.assert_called_with(AudioFrame(samples))
                audio.speak(first, SAMPLES)
                assert audio._talkback is not None
            assert audio._task is not None
            await asyncio.wait_for(audio._task, 1)
            assert audio._talkback is None
            assert connection.request.await_count == 4
            assert transport.close.call_count == 4
        finally:
            await audio.close()


async def test_silent_frames_extend_audio_timeout_but_duplicates_do_not() -> None:
    audio = TendAudio(MagicMock(), CAMERA, lan_only=False)
    silent = RtpRecord(1, 160, 17, bytes(160))
    delays: list[float] = []

    def advance(delay: float) -> None:
        delays.append(delay)
        assert len(delays) <= 2
        clock.monotonic.return_value = 125.0 if len(delays) == 1 else 150.0
        audio._receive(silent)
        clock.monotonic.return_value = 130.0 if len(delays) == 1 else 155.0

    with (
        patch("tendcam.audio.time") as clock,
        patch("asyncio.sleep", side_effect=advance),
        pytest.raises(TimeoutError),
    ):
        clock.monotonic.return_value = 100.0
        await audio._wait_for_audio_timeout()
    assert delays == [30.0, 25.0]


async def test_missing_audio_offer_retries_once_with_a_fresh_session() -> None:
    connection = CxsConnection(TEND_CONFIG)
    audio = TendAudio(connection, CAMERA, lan_only=False)
    with (
        patch.object(connection, "command", return_value="id") as command,
        patch.object(connection, "request", wraps=partial(connection.request, wait_seconds=0)),
        patch("tendcam.audio._RETRY_DELAY", 0),
    ):
        try:
            audio.subscribe(MagicMock())
            audio.subscribe(MagicMock())
            assert audio._task is not None
            await asyncio.wait_for(audio._task, 1)
            assert command.await_count == 2
            first, second = command.await_args_list
            assert first.args[0].split("|")[2] != second.args[0].split("|")[2]
            assert not connection._replies
        finally:
            await audio.close()


async def test_new_listener_recovers_audio_after_both_signaling_timeouts() -> None:
    started = asyncio.Event()
    connection = MagicMock()
    connection.request = AsyncMock(
        side_effect=[
            TendSignalingTimeout("No reply"),
            TendSignalingTimeout("No reply"),
            ("id", CxsPacket(411, source=b"rtp://relay:1234")),
        ]
    )
    connection.command = AsyncMock(side_effect=lambda *_: started.set())
    audio = TendAudio(connection, CAMERA, lan_only=False)
    first, second = MagicMock(), MagicMock()
    with (
        patch("tendcam.audio.MediaTransport", autospec=True),
        patch("tendcam.audio._RETRY_DELAY", 0),
    ):
        try:
            audio.subscribe(first)
            attempt = audio._task
            assert attempt is not None
            await asyncio.wait_for(attempt, 1)
            audio.subscribe(first)
            assert audio._task is attempt
            assert connection.request.await_count == 2
            audio.subscribe(second)
            audio.subscribe(MagicMock())
            await asyncio.wait_for(started.wait(), 1)
            assert connection.request.await_count == 3
            audio._receive(RtpRecord(1, 160, 17, SAMPLES))
            first.assert_called_once_with(AudioFrame(SAMPLES))
            second.assert_called_once_with(AudioFrame(SAMPLES))
        finally:
            await audio.close()


async def test_repeated_network_failure_stops_after_one_audio_retry() -> None:
    connection = MagicMock(request=AsyncMock(side_effect=OSError))
    audio = TendAudio(connection, CAMERA, lan_only=False)
    waiting = asyncio.Event()
    delays: list[float] = []

    async def wait_for_retry(delay: float) -> None:
        delays.append(delay)
        if len(delays) > 1:
            waiting.set()
            await asyncio.Event().wait()

    with (
        patch("tendcam.audio.time", wraps=time) as clock,
        patch("tendcam.audio.asyncio.sleep", wait_for_retry),
    ):
        try:
            clock.monotonic.return_value = 100.0
            audio.subscribe(MagicMock())
            assert audio._task is not None
            await asyncio.wait_for(audio._task, 1)
            assert connection.request.await_count == 2
            clock.monotonic.return_value += 3.0
            audio.subscribe(MagicMock())
            await asyncio.wait_for(waiting.wait(), 1)
            assert delays == [5.0, 2.0]
        finally:
            await audio.close()
    assert connection.request.await_count == 2


@pytest.mark.parametrize("shutdown", [False, True])
async def test_pending_audio_retry_is_cancelled_without_listeners(shutdown: bool) -> None:
    connection = MagicMock(request=AsyncMock(side_effect=OSError))
    audio = TendAudio(connection, CAMERA, lan_only=False)
    listener = MagicMock()
    audio.subscribe(listener)
    task = audio._task
    assert task is not None
    await asyncio.sleep(0)
    try:
        if shutdown:
            await asyncio.wait_for(audio.close(), 1)
        else:
            audio.unsubscribe(listener)
        done, _ = await asyncio.wait([task], timeout=1)
        assert task in done and task.cancelled()
    finally:
        await audio.close()
    connection.request.assert_awaited_once()


@pytest.mark.parametrize("error", [TendStreamError("No audio"), ValueError("Invalid offer")])
async def test_unsupported_audio_is_not_retried_for_each_viewer(error: Exception) -> None:
    connection = MagicMock()
    connection.request = AsyncMock(side_effect=error)
    audio = TendAudio(connection, CAMERA, lan_only=False)
    sink = MagicMock()
    audio.subscribe(sink)
    assert audio._task is not None
    await asyncio.wait_for(audio._task, 1)
    audio.subscribe(MagicMock())
    await asyncio.sleep(0)
    connection.request.assert_awaited_once()
    await audio.close()
    connection.command.assert_not_called()


async def test_repeated_candidates_keep_relay_audio_and_talkback() -> None:
    received: list[RtpRecord | None] = []
    transport = MediaTransport(
        CAMERA,
        MediaOffer("relay.example", 30000, CAMERA.aes_key, "id"),
        received.append,
        audio=True,
    )
    media = MagicMock()
    transport.channels = [_Channel(media, 5000, False), _Channel(MagicMock(), 5001, True)]
    transport._relay_ip = "198.51.100.2"
    broker = (transport._relay_ip, 30000)
    relay = (transport._relay_ip, 7000)
    announcement = candidates((CAMERA.local_ip, 6000))
    try:
        transport.on_datagram(False, announcement, broker)
        transport.on_datagram(False, _sdnk(5, b"\x01"), relay)
        transport.on_datagram(True, _sdnk(5, b"\x01"), (relay[0], 7001))
        transport.on_datagram(False, audio_packet(1), relay)
        transport.on_datagram(False, audio_packet(2), relay)
        media.sendto.reset_mock()
        transport.on_datagram(False, announcement, broker)
        assert transport.channels[0].peer == relay
        assert transport.channels[0].reprobe is None
        transport.on_datagram(False, audio_packet(3), relay)
        transport.send_talkback(SAMPLES)
        media.sendto.assert_called_with(SAMPLES, relay)
        assert None not in received
        assert [record.sequence for record in received if record] == [1, 2, 3]
    finally:
        transport.close()


@pytest.mark.parametrize("host", [CAMERA.local_ip, "198.51.100.2", "203.0.113.3"])
async def test_changed_audio_port_needs_a_new_handshake_and_decoded_frame(host: str) -> None:
    transport = MediaTransport(
        CAMERA, MediaOffer("relay.example", 30000, CAMERA.aes_key, "id"), MagicMock(), audio=True
    )
    media = MagicMock()
    transport.channels = [_Channel(media, 5000, False), _Channel(MagicMock(), 5001, True)]
    transport._relay_ip = "198.51.100.2"
    transport._camera_ips.add("203.0.113.3")
    old = (host, 6000)
    new = (host, 6002)
    transport.on_datagram(True, _sdnk(5, b"\x01"), (host, 6001))
    transport.on_datagram(False, _sdnk(5, b"\x01"), old)
    transport.on_datagram(False, audio_packet(1), old)
    transport.on_datagram(False, audio_packet(2), old)
    transport.send_talkback(SAMPLES)
    media.sendto.assert_called_once_with(SAMPLES, old)

    transport.on_datagram(False, _sdnk(4, b"\x01"), new)
    media.sendto.assert_any_call(_sdnk(4, b"\x01"), new)
    media.sendto.reset_mock()
    transport.on_datagram(False, _sdnk(5, b"\x01"), old)
    assert transport.channels[0].peer == old
    transport.on_datagram(False, audio_packet(3), new)
    transport.send_talkback(SAMPLES)
    media.sendto.assert_called_once_with(SAMPLES, old)
    media.sendto.reset_mock()
    transport.on_datagram(False, _sdnk(5, b"\x01"), new)
    assert transport.channels[0].reprobe is None
    transport.on_datagram(False, bytes(8), new)
    transport.on_datagram(False, audio_packet(4), old)
    packet = audio_packet(5)
    transport.on_datagram(False, packet[:30], new)
    transport.send_talkback(SAMPLES)
    media.sendto.assert_called_once_with(SAMPLES, old)
    media.sendto.reset_mock()
    transport.on_datagram(False, packet[:8] + packet[30:], new)
    assert transport.channels[0].peer == new
    transport.on_datagram(False, audio_packet(6), old)
    transport.send_talkback(SAMPLES)
    media.sendto.assert_called_once_with(SAMPLES, new)
    transport.close()


async def test_audio_reprobe_is_bounded_and_cancelled_on_move_and_close() -> None:
    transport = MediaTransport(
        CAMERA, MediaOffer("relay.example", 30000, CAMERA.aes_key, "id"), MagicMock(), audio=True
    )
    media = MagicMock()
    control = MagicMock()
    transport.channels = [_Channel(media, 5000, False), _Channel(control, 5001, True)]
    transport.on_datagram(True, _sdnk(5, b"\x01"), (CAMERA.local_ip, 6001))
    transport.on_datagram(False, _sdnk(5, b"\x01"), (CAMERA.local_ip, 6000))
    attempts: list[int] = []
    finished = asyncio.Event()

    def send(packet: bytes, peer: tuple[str, int]) -> None:
        if packet[7] == 4:
            attempts.append(peer[1])
            if len(attempts) == 4:
                finished.set()

    media.sendto.side_effect = send
    with patch("tendcam.media._PROBE_INTERVAL", 0.001):
        for port in [6002, 6004, 6004]:
            transport.on_datagram(False, _sdnk(4, b"\x01"), (CAMERA.local_ip, port))
        await asyncio.wait_for(finished.wait(), 1)
    assert attempts == [6002, 6004, 6004, 6004]
    remaining = transport.channels[0].reprobe
    assert remaining is None
    control.sendto.assert_not_called()
    transport.on_datagram(False, _sdnk(4, b"\x01"), (CAMERA.local_ip, 6006))
    timer = transport.channels[0].reprobe
    transport.close()
    assert timer is not None and timer.cancelled()


@pytest.mark.parametrize(
    ("numbers", "expected"),
    [
        ([1, 3, 2, 4], [1, 2, 3, 4]),
        ([1, 3, 2], [1, 2, 3]),
        ([1, 2, 2, 3, 1], [1, 2, 3]),
        ([65535, 65537, 65536], [255, 0, 1]),
    ],
)
async def test_camera_audio_plays_once_in_source_order(
    numbers: list[int], expected: list[int]
) -> None:
    audio = TendAudio(MagicMock(), CAMERA, lan_only=False)
    played: list[AudioFrame] = []
    audio._listeners.add(played.append)
    transport = MediaTransport(
        CAMERA, MediaOffer("relay.example", 30000, CAMERA.aes_key, "id"), audio._receive, audio=True
    )
    peer = (CAMERA.local_ip, 6000)
    transport.channels = [
        _Channel(MagicMock(), 5000, False, peer, True),
        _Channel(MagicMock(), 5001, True),
    ]
    for number in numbers:
        transport.on_datagram(False, audio_packet(number), peer)
    await asyncio.sleep(0.055)
    assert [frame.samples[0] for frame in played] == expected
    assert all(frame.skipped_samples == 0 for frame in played)
    transport.close()


@pytest.mark.parametrize("recover_first", [False, True])
async def test_audio_gaps_keep_their_own_reordering_deadlines(recover_first: bool) -> None:
    played: list[AudioFrame] = []
    playout = AudioPlayout(played.append)
    loop = asyncio.get_running_loop()
    with (
        patch.object(loop, "time", return_value=100.0) as clock,
        patch.object(loop, "call_at") as timer,
    ):
        playout.receive(RtpRecord(1, 0, 17, b"a"))
        playout.receive(RtpRecord(3, 2, 17, b"c"))
        clock.return_value = 100.035
        playout.receive(RtpRecord(5, 4, 17, b"e"))
        if recover_first:
            playout.receive(RtpRecord(2, 1, 17, b"b"))
            expected = [AudioFrame(b"a"), AudioFrame(b"b"), AudioFrame(b"c")]
        else:
            deadline, callback, *args = timer.call_args.args
            assert deadline == pytest.approx(100.040)
            clock.return_value = deadline
            callback(*args)
            expected = [AudioFrame(b"a"), AudioFrame(b"c", skipped_samples=1)]
        assert played == expected
        assert timer.call_args.args[0] == pytest.approx(100.075)
        clock.return_value = 100.047
        playout.receive(RtpRecord(4, 3, 17, b"d"))
        playout.receive(RtpRecord(6, 5, 17, b"f"))
        assert played == [*expected, AudioFrame(b"d"), AudioFrame(b"e"), AudioFrame(b"f")]
        assert playout._timer is None


async def test_audio_buffer_limit_only_skips_the_first_missing_packet() -> None:
    played: list[AudioFrame] = []
    playout = AudioPlayout(played.append)
    try:
        for sequence in (1, 3, 5, 6, 7, 8, 9, 10, 11):
            playout.receive(RtpRecord(sequence, sequence, 17, bytes([sequence])))
        assert [frame.samples[0] for frame in played] == [1, 3]
        playout.receive(RtpRecord(4, 4, 17, bytes([4])))
        assert [frame.samples[0] for frame in played] == [1, *range(3, 12)]
    finally:
        playout.reset()


@pytest.mark.parametrize("change_peer", [False, True])
async def test_new_audio_source_discards_delayed_samples(change_peer: bool) -> None:
    audio = TendAudio(MagicMock(), CAMERA, lan_only=False)
    played: list[AudioFrame] = []
    audio._listeners.add(played.append)
    audio._receive(RtpRecord(1, 0, 17, SAMPLES))
    audio._receive(RtpRecord(3, 320, 17, b"late"))
    if change_peer:
        audio._receive(None)
    audio._receive(RtpRecord(100, 12345, 17 if change_peer else 18, b"new"))
    await asyncio.sleep(0.06)
    assert played == [AudioFrame(SAMPLES), AudioFrame(b"new")]


async def test_last_listener_leaves_as_udp_setup_completes() -> None:
    connection = MagicMock()
    connection.request = AsyncMock(return_value=("id", CxsPacket(411, source=b"rtp://relay:1234")))
    connection.command = AsyncMock()
    audio = TendAudio(connection, CAMERA, lan_only=False)
    listener = MagicMock()

    async def bind(transport: MediaTransport) -> None:
        async def connected() -> bool:
            transport._connected.set()
            audio.unsubscribe(listener)
            return True

        transport._connected = MagicMock(wait=connected, is_set=MagicMock(return_value=False))

    with patch.object(MediaTransport, "_bind", bind):
        audio.subscribe(listener)
        task = audio._task
        assert task is not None
        try:
            done, _ = await asyncio.wait([task], timeout=0.5)
            assert task in done and task.cancelled()
        finally:
            if not task.done():
                task.cancel()
            await asyncio.wait_for(audio.close(), 1)
    assert connection.command.await_count == 1
    assert connection.command.await_args.args[0].startswith("stop-audio-receive|")


@pytest.mark.parametrize("pause", [2, 30])
async def test_microphone_after_a_pause_requires_recent_camera_audio(pause: int) -> None:
    audio = TendAudio(MagicMock(), CAMERA, lan_only=False)
    transport = MagicMock(camera=CAMERA, ssrc=17)
    audio._transport = transport
    listener = MagicMock()
    audio._listeners.add(listener)
    try:
        with patch("tendcam.audio.time") as clock:
            clock.monotonic.return_value = 1.0
            clock.time_ns.return_value = 1_000_000
            audio._receive(RtpRecord(1, 160, 17, SAMPLES))
            audio.speak(listener, bytes(80))
            clock.monotonic.return_value += pause
            audio.speak(listener, SAMPLES[:80])
            transport.send_talkback.assert_not_called()
            clock.monotonic.return_value += 0.01
            audio.speak(listener, SAMPLES[80:])
        if pause == 30:
            transport.send_talkback.assert_not_called()
            assert audio._talkback is None
            return
        assert transport.send_talkback.call_args.args[0][25] == 7
        assert audio._talkback is not None and audio._talkback._pending == SAMPLES
    finally:
        audio.unsubscribe(listener)


async def test_late_offer_cannot_complete_a_new_audio_request() -> None:
    connection = CxsConnection(TEND_CONFIG)
    reader = asyncio.StreamReader()
    connection._reader = reader
    sent = asyncio.Event()
    connection._writer = MagicMock(drain=AsyncMock(side_effect=sent.set), wait_closed=AsyncMock())
    connection._read_task = asyncio.create_task(connection._read_loop())

    def offer(session_id: str, port: int) -> bytes:
        body = f"accept-audio-receive|alias|{session_id}|9|".encode()
        return encode_cxs_packet(CxsPacket(411, body, source=f"rtp://relay:{port}".encode()))

    try:
        first = asyncio.create_task(request_audio(connection, CAMERA, "alias:1234"))
        await asyncio.wait_for(sent.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        sent.clear()
        second = asyncio.create_task(request_audio(connection, CAMERA, "alias:123"))
        await asyncio.wait_for(sent.wait(), 1)
        reader.feed_data(offer("alias:1234", 4000) + offer("alias:123", 5000))
        assert (await asyncio.wait_for(second, 1)).relay_port == 5000
    finally:
        reader.feed_eof()
        await connection.aclose()


async def test_rtsp_audio_round_trip_over_negotiated_relay(
    live: TendLiveStream, open_session: AsyncMock
) -> None:
    relay = ("198.51.100.2", 7000)
    voice = bytes(range(160))
    sent = asyncio.Event()
    media = MagicMock()

    def send(data: bytes, peer: tuple[str, int]) -> None:
        if data.endswith(voice + bytes(4)) and peer == relay:
            sent.set()

    async def connect(transport: MediaTransport) -> None:
        transport.channels = [_Channel(media, 5000, False), _Channel(MagicMock(), 5001, True)]
        transport._relay_ip = relay[0]
        transport.on_datagram(False, _sdnk(5, b"\x01"), relay)
        transport.on_datagram(True, _sdnk(5, b"\x01"), (relay[0], relay[1] + 1))
        transport.on_datagram(False, audio_packet(1), relay)

    media.sendto.side_effect = send
    connection = MagicMock(command=AsyncMock())
    audio = TendAudio(connection, CAMERA, lan_only=False)
    open_session.return_value.audio = audio
    offer = MediaOffer("relay.example", 30000, CAMERA.aes_key, "id")
    try:
        with (
            patch("tendcam.audio.request_audio", return_value=offer),
            patch.object(MediaTransport, "punch", connect),
        ):
            async with RtspViewers() as viewers:
                url = await live.source_url(audio=True)
                client = await viewers.play(url, tracks=("audio", "speaker"))
                channel, packet = await asyncio.wait_for(client.packet(), 1)
                assert channel == 0 and microphone_samples(packet) == bytes([1]) * 160
                media.sendto.assert_not_called()
                client.writer.write(next(RtpTrack(2).audio(voice)))
                await asyncio.wait_for(sent.wait(), 1)
                await live.close_source(audio=True)
                await audio.close()
                media.close.assert_called_once()
                open_session.assert_awaited_once()
    finally:
        await audio.close()
