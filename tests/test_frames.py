"""Frame assembly across Tend datagram boundaries."""

import struct

import pytest

from tendcam.frames import RtpRecord, TendFrameAssembler
from tests.tend import audio_packet


def _rtp(*frames: bytes) -> bytes:
    records = b"".join(struct.pack("<I", len(frame)) + frame for frame in frames)
    payload = b"w1" + struct.pack("<I", len(records) + 4) + bytes(4) + records
    return b"\x80\x60" + struct.pack(">HII", 7, 1000, 123) + payload


def _fragment(number: int, part: int, data: bytes) -> bytes:
    return struct.pack("<II", number, part) + data


@pytest.mark.parametrize("split", [1, 12, 15, 18, 80])
def test_audio_emits_at_the_last_fragment_without_another_packet(split: int) -> None:
    frames: list[RtpRecord] = []
    packets: list[bytes] = []
    assembler = TendFrameAssembler("0123456789abcdef", frames.append, packets.append, audio=True)
    rtp = audio_packet(1)[8:]
    assembler.receive(_fragment(1, 0, rtp[:split]))
    assert not frames and not packets
    assembler.receive(_fragment(1, 1, rtp[split:]))
    assert frames == [RtpRecord(1, 160, 17, bytes([1]) * 160)]
    assert packets == [rtp]
    assembler.receive(audio_packet(2))
    assert [record.sequence for record in frames] == [1, 2]


def test_invalid_audio_never_confirms_a_route_or_contaminates_the_next_packet() -> None:
    frames: list[RtpRecord] = []
    packets: list[bytes] = []
    assembler = TendFrameAssembler("0123456789abcdef", frames.append, packets.append, audio=True)
    assembler.receive(audio_packet(1)[:-1])
    assembler.receive(audio_packet(2) + b"extra")
    assembler.receive(audio_packet(3).replace(b"wa", b"w1"))
    assert not frames and not packets
    assembler.receive(audio_packet(4))
    assert [record.sequence for record in frames] == [4]
    assert packets == [audio_packet(4)[8:]]


@pytest.mark.parametrize("chunk_size", [1, 7, 12, 64])
def test_fragmented_packet_emits_all_records_once_at_the_next_boundary(chunk_size: int) -> None:
    frames: list[RtpRecord] = []
    packets: list[bytes] = []
    assembler = TendFrameAssembler("0123456789abcdef", frames.append, packets.append)
    first = b"\x00\x00\x00\x01\x65\x88\x84"
    second = b"\x00\x00\x00\x01\x41\x01"
    rtp = _rtp(first, second)
    for part, offset in enumerate(range(0, len(rtp), chunk_size)):
        assembler.receive(_fragment(1, part, rtp[offset : offset + chunk_size]))
    assert frames == []
    assert packets == []

    following = _rtp(second)
    assembler.receive(_fragment(2, 0, following))
    assert frames == [RtpRecord(7, 1000, 123, first), RtpRecord(7, 1000, 123, second)]
    assert packets == [rtp]

    assembler.receive(_fragment(3, 0, b"next"))
    assert [record.data for record in frames] == [first, second, second]
    assert packets == [rtp, following]


@pytest.mark.parametrize("invalid", [b"", bytes(11), b"\x40" + bytes(11)])
def test_invalid_packet_is_dropped_without_corrupting_the_following_frame(invalid: bytes) -> None:
    frames: list[RtpRecord] = []
    packets: list[bytes] = []
    assembler = TendFrameAssembler("0123456789abcdef", frames.append, packets.append)
    assembler.receive(_fragment(1, 0, invalid))
    assembler.receive(b"short")
    rtp = _rtp(b"frame")
    assembler.receive(_fragment(2, 0, rtp))
    assert frames == []
    assert packets == []

    assembler.receive(_fragment(3, 0, b"next"))
    assert frames == [RtpRecord(7, 1000, 123, b"frame")]
    assert packets == [rtp]
