# tendcam

An unofficial asyncio client for Tend TC cameras. It shares one camera session
between local HTTP readers and delivers the original H.264 video.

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

## Development

Requires Python 3.12 or newer.

```sh
python -m pip install -e '.[test]'
ruff check .
ruff format --check .
mypy
python -m pytest
```

## Credits

The camera protocol is adapted from [homebridge-myq-camera](https://github.com/KyleBoyer/homebridge-myq-camera)
by Kyle Boyer. Camera discovery and protocol tests include contributions by
[Katherine Dubé](https://github.com/bvdcode/home-assistant-myq/pull/7).
