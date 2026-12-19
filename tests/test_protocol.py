"""Protocol and local stream checks for TC cameras."""

from __future__ import annotations

import struct
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.padding import PKCS7

from tendcam.frames import RtpRecord
from tendcam.media import MediaTransport, _Channel
from tendcam.protocol import (
    CxsPacket,
    MediaOffer,
    TendCamera,
    TendCameraNotFoundError,
    TendCameraTarget,
    TendStreamError,
    _sdnk,
    decode_video_payload,
    encode_cxs_packet,
    load_properties,
    parse_cameras,
    parse_peer_packet,
    register_packet,
    store_properties,
)
from tendcam.signaling import request_audio

# Shape of Tend's login reply: "<account alias>:<camera MAC>,<caps>", GSN = attached opener.
DEVICE_INFO_LIST = (
    "myqalias:00:00:5E:00:53:01,AES=0123456789abcdef+GSN=door-2+LIP=192.168.1.20\n"
    "myqalias:00:00:5E:00:53:02,AES=abcdef0123456789+GSN=door-1+LIP=192.168.1.21"
)


def test_tend_cxs_and_udp_packets_match_protocol_layout() -> None:
    properties = {"CorrelationID": "LOG-test", "CX_DSTID": "myq:test", "multiline": "one\ntwo"}
    assert load_properties(store_properties(properties)) == properties

    packet = encode_cxs_packet(CxsPacket(519, b"body", source=b"source"))
    assert packet[:2] == b"A\x03"
    assert struct.unpack_from("<H", packet, 13)[0] == 519
    assert struct.unpack_from("<I", packet, 7)[0] == 4
    assert packet[27 + 16 : 27 + 16 + 6] == b"source"

    register = register_packet("myq123", "10.0.1.2", 20000, False)
    assert register[:4] == b"SDNK"
    assert register[7] == 1
    assert struct.unpack_from(">I", register, 16)[0] == len(register) - 20
    assert register[24] == ord("V")
    assert struct.unpack_from(">H", register, 45)[0] == 20000
    assert parse_peer_packet(bytes(109)) == []


def test_load_properties_follows_java_rules() -> None:
    text = (
        b"# a comment cannot continue \\\n"
        b"key1 = = value\n"
        b"key2==abc\n"
        b"key3:long \\\n"
        b"    value\n"
        b"key4 = ends with backslash \\\\\n"
        b"esc\\=aped=v\n"
        b"\fkey5\tv5\r\n"
        b"! another comment\n"
    )
    assert load_properties(text) == {
        "key1": "= value",
        "key2": "=abc",
        "key3": "long value",
        "key4": "ends with backslash \\",
        "esc=aped": "v",
        "key5": "v5",
    }


def test_tend_video_payload_decrypts_h264_record() -> None:
    frame = b"\x00\x00\x00\x01\x65\x88\x84"
    combined = struct.pack("<I", len(frame)) + frame
    padder = PKCS7(128).padder()
    padded = padder.update(combined) + padder.finalize()
    iv = bytes(range(16))
    key = b"0123456789abcdef"
    encryptor = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    encrypted = iv + encryptor.update(padded) + encryptor.finalize()
    body = b"\x20\x00\x00\x00" + encrypted
    payload = b"w1" + struct.pack("<I", len(body)) + body
    assert decode_video_payload(payload, key.decode()) == [frame]
    assert decode_video_payload(payload, "wrong") == []

    frames: list[RtpRecord | None] = []
    transport = MediaTransport(
        TendCamera("12345", "12345:aa:bb", key.decode(), "192.168.1.20"),
        MediaOffer("192.168.1.30", 30000, key.decode(), "LOG-test"),
        frames.append,
    )
    rtp = b"\x80\x60" + struct.pack(">HII", 7, 1000, 123) + payload
    transport.channels = [_Channel(MagicMock(), 20000, False), _Channel(MagicMock(), 20001, True)]
    peer = ("192.168.1.20", 9808)
    transport.on_datagram(False, struct.pack("<II", 1, 0) + rtp[:12], peer)
    transport.on_datagram(False, struct.pack("<II", 1, 1) + rtp[12:], peer)
    transport.on_datagram(False, struct.pack("<II", 2, 0) + b"next", peer)
    assert frames == [RtpRecord(7, 1000, 123, frame)]
    report = transport._receiver.report()
    assert report is not None
    assert report[:2] == b"\x81\xc9"


def test_tend_camera_selection_data_and_nals() -> None:
    cameras = parse_cameras({"device-info-list": DEVICE_INFO_LIST})
    assert [camera.opener_serial for camera in cameras] == ["door-2", "door-1"]
    assert [camera.device_id for camera in cameras] == ["myqalias", "myqalias"]
    assert cameras[1].destination == "myqalias:00:00:5E:00:53:02"
    assert cameras[0].local_ip == "192.168.1.20"


@pytest.mark.parametrize(
    "source",
    [
        b"rtp://relay:0",
        b"rtp://relay:65536",
        b"rtp://relay:123abc",
        b"rtp://relay:999.5",
        b"rtp://relay:" + b"9" * 5000,
        b"rtp://relay\x00:1234",
        b"rtp://relay..example:1234",
        b"rtp://" + b"a" * 64 + b".example:1234",
    ],
    ids=["zero", "overflow", "suffix", "fraction", "oversized", "nul", "empty-label", "long-label"],
)
async def test_invalid_relay_endpoint_is_a_stream_error(source: bytes) -> None:
    camera = TendCamera("alias", "alias:mac", "0123456789abcdef", "192.168.1.20")
    connection = MagicMock(request=AsyncMock(return_value=("id", CxsPacket(411, source=source))))
    with pytest.raises(TendStreamError):
        await request_audio(connection, camera, "alias:1")


@pytest.mark.parametrize("port", [1, 65535])
async def test_relay_port_limits_are_inclusive(port: int) -> None:
    camera = TendCamera("alias", "alias:mac", "0123456789abcdef", "192.168.1.20")
    packet = CxsPacket(411, source=f"rtp://relay:{port}".encode())
    connection = MagicMock(request=AsyncMock(return_value=("id", packet)))
    assert (await request_audio(connection, camera, "alias:1")).relay_port == port


def test_video_transport_ignores_datagrams_from_unknown_hosts() -> None:
    frames: list[RtpRecord | None] = []
    transport = MediaTransport(
        TendCamera("myqalias", "myqalias:mac", "0123456789abcdef", "192.168.1.20"),
        MediaOffer("relay.example", 30000, "0123456789abcdef", "LOG-test"),
        frames.append,
    )
    transport._relay_ip = "203.0.113.5"
    transport.channels = [_Channel(MagicMock(), 20000, False), _Channel(MagicMock(), 20001, True)]
    media = struct.pack("<II", 1, 0) + bytes(16)
    announced = bytearray(110)
    announced[:4] = b"SDNK"
    announced[7] = 2
    announced[20:24] = bytes((198, 51, 100, 7))
    struct.pack_into(">H", announced, 40, 9808)

    with patch.object(transport._frames, "receive") as media_receiver:
        stranger = ("192.168.1.99", 9808)
        transport.on_datagram(False, bytes(announced), stranger)
        transport.on_datagram(False, _sdnk(5, b"\x01"), stranger)
        transport.on_datagram(False, media, stranger)
        transport.on_datagram(False, _sdnk(5, b"\x01"), ("198.51.100.7", 9808))
        assert transport.channels[0].peer is None
        media_receiver.assert_not_called()

        transport.on_datagram(False, bytes(announced), ("203.0.113.5", 30000))
        transport.on_datagram(False, _sdnk(5, b"\x01"), ("198.51.100.7", 9808))
        assert transport.channels[0].connected
        transport.on_datagram(False, media, ("192.168.1.20", 9808))
        media_receiver.assert_called_once_with(media)


@pytest.mark.parametrize(
    "target",
    [
        TendCameraTarget(opener_serial="door-1"),
        TendCameraTarget(destination="alias:mac1"),
    ],
)
def test_duplicate_camera_identity_is_rejected(target: TendCameraTarget) -> None:
    camera = TendCamera("alias", "alias:mac1", "key", "192.0.2.1", "door-1")
    with pytest.raises(TendStreamError, match="ambiguous"):
        target.select([camera, camera])


@pytest.mark.parametrize(
    "opener,destination",
    [(None, None), ("", None), (None, ""), ("door", "alias:mac"), ("door", "")],
)
def test_stream_target_requires_exactly_one_identity(
    opener: str | None, destination: str | None
) -> None:
    with pytest.raises(ValueError):
        TendCameraTarget(opener, destination)


def test_missing_camera_reports_counts_without_identifiers() -> None:
    camera = TendCamera("account", "account:mac1", "key", "192.0.2.1", "other-opener")
    with pytest.raises(TendCameraNotFoundError) as raised:
        TendCameraTarget(opener_serial="missing").select([camera])
    assert str(raised.value) == (
        "TC camera was not listed by Tend signaling (1 listed, 1 with an opener)"
    )
