# tendcam

An unofficial asyncio client for Tend TC cameras. It handles broker signaling, camera selection,
UDP video transport, RTP reception and H.264 frame assembly.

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
