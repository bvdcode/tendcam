# tendcam

[![Release](https://github.com/bvdcode/tendcam/actions/workflows/publish.yml/badge.svg)](https://github.com/bvdcode/tendcam/actions/workflows/publish.yml)
[![PyPI](https://img.shields.io/pypi/v/tendcam.svg)](https://pypi.org/project/tendcam/)
[![Python](https://img.shields.io/pypi/pyversions/tendcam.svg)](https://pypi.org/project/tendcam/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Support_on_Ko--fi-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bvdcode)

An asyncio client for Tend TC cameras. It shares one camera session
between local HTTP and RTSP readers. The default HTTP source delivers the
original H.264 video.

## Live video

The caller provides the partner ID, a TLS context and an async callback that
returns a valid myQ access token. Use the opener serial for an attached camera
or `TendCameraTarget(destination=...)` for a standalone camera.

```python
from collections.abc import Awaitable, Callable

from tendcam import TendCameraTarget, TendConfig, TendLiveStream


async def watch(
    config: TendConfig,
    opener_serial: str,
    access_token: Callable[[], Awaitable[str]],
    play: Callable[[str], Awaitable[None]],
) -> None:
    async def target() -> TendCameraTarget:
        return TendCameraTarget(opener_serial=opener_serial)

    stream = TendLiveStream(target, access_token, config=config)
    try:
        await play(await stream.source_url())
    finally:
        await stream.close()
```

The URL listens on loopback. Opening it starts the camera session. The session
stays open for 60 seconds after the last viewer disconnects unless closed sooner.
For a player with a short connection timeout, call `await stream.prepare_for_playback()`
before opening the URL.

If preparing the target fails, raise `TendSourceError(error, retry_after=seconds)`
from the callback to preserve the service's retry delay. The stream waits at
least 30 seconds before trying to prepare the target again.

## Two-way audio

Use `await stream.source_url(audio=True)` for an RTSP source on loopback.
An RTSP client can receive the camera microphone by selecting the `audio`
track. An ONVIF backchannel client such as go2rtc can additionally negotiate
the `speaker` track for microphone input. Both use G.711 µ-law at 8 kHz.
Clients that select only video receive H.264 only.

An audio subscription starts when the first client selects an audio track.
The speaker opens only after receiving camera audio and microphone samples.
One microphone can talk at a time. Audio uses the same network policy as video,
including relay connections unless `lan_only=True` is set.

Use `await stream.close_source(audio=True)` to disconnect the RTSP readers
without interrupting HTTP viewers. `await stream.close()` releases both sources
and the camera session.

## Development

Requires Python 3.12 or newer.

```sh
python -m pip install -e '.[test]'
ruff check .
ruff format --check .
mypy
python -m pytest
```
