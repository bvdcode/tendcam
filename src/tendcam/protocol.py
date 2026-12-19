"""Tend packet formats and camera descriptions.

Adapted from homebridge-myq-camera. See LICENSE.
"""

from __future__ import annotations

import ipaddress
import re
import struct
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.padding import PKCS7

_CXS_HEADER = 27
_MAX_CXS_PACKET = 2 * 1024 * 1024
_SDNK_MAGIC = b"SDNK"
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_PROPERTY_SPACE = " \t\f"


class TendStreamError(Exception):
    """A TC camera stream could not be opened or read."""


class TendCameraNotFoundError(TendStreamError):
    """No camera in the signaling reply matches the requested identity."""


@dataclass(slots=True)
class CxsPacket:
    """A broker command envelope before binary CXS serialization."""

    action: int
    body: bytes = b""
    options: bytes = bytes(16)
    source: bytes = b""
    result: int = 2
    destination: bytes = b"**"


def encode_cxs_packet(packet: CxsPacket) -> bytes:
    """Encode a CXS command or login packet."""
    if len(packet.options) % 16 or len(packet.destination) != 2:
        raise TendStreamError("Invalid CXS packet options")
    header_length = _CXS_HEADER + len(packet.options) + len(packet.source)
    if header_length > 65535 or len(packet.body) > _MAX_CXS_PACKET:
        raise TendStreamError("CXS packet is too large")
    header = bytearray(_CXS_HEADER)
    header[0:2] = b"A\x03"
    struct.pack_into(
        "<HHBIHHH",
        header,
        2,
        header_length,
        len(packet.options),
        0,
        len(packet.body),
        121,
        packet.action,
        packet.result,
    )
    header[17:19] = packet.destination
    return bytes(header) + packet.options + packet.source + packet.body


def _escape_property(value: str, *, key: bool = False) -> str:
    escaped = []
    for index, char in enumerate(value):
        if char == "\\":
            escaped.append("\\\\")
        elif char in "\t\n\r\f":
            escaped.append("\\" + {"\t": "t", "\n": "n", "\r": "r", "\f": "f"}[char])
        elif char in "=:" or (key and char in " #!") or (index == 0 and char == " "):
            escaped.append("\\" + char)
        elif ord(char) < 32 or ord(char) > 126:
            escaped.append(f"\\u{ord(char):04x}")
        else:
            escaped.append(char)
    return "".join(escaped)


def store_properties(values: dict[str, str]) -> bytes:
    """Encode the Java properties payload expected by the CXS broker."""
    lines = ["#myQ TC camera"]
    lines.extend(
        f"{_escape_property(k, key=True)}={_escape_property(v)}" for k, v in values.items()
    )
    return ("\n".join(lines) + "\n").encode("latin1")


def _unescape_property(value: str) -> str:
    return re.sub(
        r"\\(u[0-9a-fA-F]{4}|.)",
        lambda item: (
            chr(int(item[1][1:], 16))
            if item[1].startswith("u") and len(item[1]) == 5
            else {"t": "\t", "n": "\n", "r": "\r", "f": "\f"}.get(item[1], item[1])
        ),
        value,
    )


def load_properties(data: bytes) -> dict[str, str]:
    """Decode Java properties: comments, continuations, separators, and escapes."""
    result: dict[str, str] = {}
    lines = iter(_LINE_BREAK.split(data.decode("latin1")))
    for physical in lines:
        line = physical.lstrip(_PROPERTY_SPACE)
        if not line or line[0] in "#!":
            continue
        # An odd run of trailing backslashes continues the line; its leading space is dropped.
        while (len(line) - len(line.rstrip("\\"))) % 2:
            line = line[:-1] + next(lines, "").lstrip(_PROPERTY_SPACE)
        key_end = 0
        while key_end < len(line) and line[key_end] not in "=:" + _PROPERTY_SPACE:
            key_end += 2 if line[key_end] == "\\" else 1
        value = line[key_end:].lstrip(_PROPERTY_SPACE)
        if value[:1] in ("=", ":"):
            value = value[1:].lstrip(_PROPERTY_SPACE)
        result[_unescape_property(line[:key_end])] = _unescape_property(value)
    return result


@dataclass(slots=True)
class TendCamera:
    """A signaling destination and the transport parameters returned for that camera."""

    device_id: str
    destination: str
    aes_key: str
    local_ip: str
    opener_serial: str = ""


@dataclass(frozen=True, slots=True)
class TendCameraTarget:
    """Identify exactly one camera by its opener or resolved signaling destination."""

    opener_serial: str | None = None
    destination: str | None = None

    def __post_init__(self) -> None:
        if (self.opener_serial is None) == (self.destination is None):
            raise ValueError("Provide exactly one camera identity")
        value = self.opener_serial if self.opener_serial is not None else self.destination
        if not value:
            raise ValueError("Camera identity must not be empty")

    def select(self, cameras: list[TendCamera]) -> TendCamera:
        """Reject missing or ambiguous destinations instead of selecting another camera."""
        if self.destination is not None:
            matches = [camera for camera in cameras if camera.destination == self.destination]
        else:
            matches = [camera for camera in cameras if camera.opener_serial == self.opener_serial]
        if not matches:
            with_opener = sum(1 for camera in cameras if camera.opener_serial)
            raise TendCameraNotFoundError(
                "TC camera was not listed by Tend signaling "
                f"({len(cameras)} listed, {with_opener} with an opener)"
            )
        if len(matches) != 1:
            raise TendStreamError("TC camera identity is ambiguous in Tend signaling")
        return matches[0]


type CameraTargetSupplier = Callable[[], Awaitable[TendCameraTarget]]


def parse_cameras(properties: dict[str, str]) -> list[TendCamera]:
    """Read the camera capabilities supplied by the Tend broker.

    Each destination is "<account alias>:<camera MAC>"; GSN names the attached opener.
    """
    cameras = []
    for line in properties.get("device-info-list", "").splitlines():
        destination, separator, capabilities = line.partition(",")
        if not separator or ":" not in destination:
            continue
        device_id = destination.split(":", 1)[0]
        raw = dict(item.split("=", 1) for item in capabilities.split("+") if "=" in item)
        cameras.append(
            TendCamera(
                device_id,
                destination,
                raw.get("AES", ""),
                raw.get("LIP", ""),
                raw.get("GSN", ""),
            )
        )
    return cameras


@dataclass(slots=True)
class MediaOffer:
    """The relay allocation and encryption context for one requested media session."""

    relay_host: str
    relay_port: int
    aes_key: str
    correlation: str


def _sdnk(kind: int, payload: bytes) -> bytes:
    header = bytearray(20)
    header[:4] = _SDNK_MAGIC
    header[4:7] = b"\x01\x00\x00"
    header[7] = kind
    struct.pack_into(">I", header, 16, len(payload))
    return bytes(header) + payload


def _media_id(device_id: str, kind: bytes) -> bytes:
    return (kind + b"_" + device_id.encode("ascii"))[:32].ljust(32, b"\x00")


def register_packet(
    device_id: str, local_ip: str, port: int, control: bool, kind: bytes = b"V"
) -> bytes:
    """Register an RTP or RTCP UDP port with the Tend relay."""
    media_id = _media_id(device_id, kind)
    payload = (
        bytes((1, 0, 0, int(control)))
        + kind
        + ipaddress.IPv4Address(local_ip).packed
        + bytes(16)
        + struct.pack(">H", port)
        + media_id
        + media_id
    )
    return _sdnk(1, payload)


def parse_peer_packet(data: bytes) -> list[tuple[str, int]]:
    """Read candidate camera IP and UDP ports from the relay response."""
    if len(data) != 110 or data[:4] != _SDNK_MAGIC or data[7] != 2:
        return []
    peers = []
    for offset in range(20, 108, 22):
        address = data[offset : offset + 4]
        port = struct.unpack_from(">H", data, offset + 20)[0]
        if any(address) and port:
            peers.append((str(ipaddress.IPv4Address(address)), port))
    return peers


def _decrypt(aes_key: str, blob: bytes) -> bytes:
    if len(aes_key) != 16 or len(blob) < 32:
        raise ValueError("Invalid Tend media encryption parameters")
    decryptor = Cipher(algorithms.AES(aes_key.encode("ascii")), modes.CBC(blob[:16])).decryptor()
    padded = decryptor.update(blob[16:]) + decryptor.finalize()
    unpadder = PKCS7(128).unpadder()
    return unpadder.update(padded) + unpadder.finalize()


def media_payload_size(data: bytes | bytearray, offset: int = 0) -> int | None:
    """Read the total Tend payload size once its type and length are available."""
    if len(data) < offset + 6:
        return None
    return 6 + int.from_bytes(data[offset + 2 : offset + 6], "little")


def _media_records(payload: bytes, aes_key: str, magic: bytes) -> bytes:
    if len(payload) < 10 or payload[:2] != magic or media_payload_size(payload) != len(payload):
        return b""
    combined = payload[10:]
    if payload[6] >> 5 == 1:
        try:
            return _decrypt(aes_key, combined)
        except ValueError:
            return b""
    return combined


def decode_audio_payload(payload: bytes, aes_key: str) -> list[bytes]:
    """Read G.711 mu-law audio, excluding the Tend record header."""
    combined = _media_records(payload, aes_key, b"wa")
    if len(combined) <= 8 or payload[6] & 31 != 2:
        return []
    size = struct.unpack_from("<I", combined)[0]
    if size <= 4 or len(combined) not in (size + 4, size + 8):
        return []
    return [combined[8:]]


def decode_video_payload(payload: bytes, aes_key: str) -> list[bytes]:
    """Extract H.264 access units from a Tend RTP media payload."""
    combined = _media_records(payload, aes_key, b"w1")
    records = []
    offset = 0
    while offset + 4 <= len(combined):
        record_length = struct.unpack_from("<I", combined, offset)[0]
        offset += 4
        if record_length == 0 or offset + record_length > len(combined):
            break
        records.append(combined[offset : offset + record_length])
        offset += record_length
    return records
