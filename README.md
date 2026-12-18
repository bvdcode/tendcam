# tendcam

An asyncio client for Tend TC cameras. It handles broker signaling, camera selection,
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
