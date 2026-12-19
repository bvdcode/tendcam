"""Loopback HTTP source for raw H.264 video."""

import secrets
from collections.abc import Callable, Coroutine

from aiohttp import web

_SHUTDOWN_TIMEOUT = 0.1


class HttpVideoServer:
    """Serve raw H.264 on an unguessable loopback URL."""

    def __init__(
        self, play: Callable[[web.Request], Coroutine[object, object, web.StreamResponse]]
    ) -> None:
        self._play = play
        self._runner: web.AppRunner | None = None
        self._url: str | None = None

    async def url(self) -> str:
        """Bind only when a video source is requested."""
        if self._url is not None:
            return self._url
        path = "/" + secrets.token_urlsafe(24) + ".h264"
        app = web.Application()
        app.router.add_get(path, self._play, allow_head=False)
        runner = web.AppRunner(
            app, access_log=None, handler_cancellation=True, shutdown_timeout=_SHUTDOWN_TIMEOUT
        )
        try:
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            self._url = f"{site.name}{path}"
            self._runner = runner
            return self._url
        finally:
            if self._runner is None:
                await runner.cleanup()

    async def close(self) -> None:
        """Disconnect HTTP readers and release the listener."""
        if self._runner is not None:
            runner, self._runner = self._runner, None
            self._url = None
            await runner.cleanup()
