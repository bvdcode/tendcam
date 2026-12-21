"""Shared camera startup and recovery after interrupted playback."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from .protocol import TendStreamError

_RETRY_DELAY = 30.0


class TendSourceError(TendStreamError):
    """A camera or credential supplier failed before the stream could open."""

    def __init__(self, cause: Exception, *, retry_after: float | None = None) -> None:
        super().__init__(type(cause).__name__)
        self.retry_after = retry_after


def error_category(error: Exception) -> str:
    """Expose the failure category without including credentials or response data."""
    return str(error) if isinstance(error, TendSourceError) else type(error).__name__


@dataclass(slots=True)
class Playback:
    """Follow a single player's current preload preference and activity."""

    preload_enabled: Callable[[], bool] | None = None
    active: Callable[[], bool] | None = None

    @property
    def preloading(self) -> bool:
        return self.preload_enabled is not None and self.preload_enabled()


@dataclass(slots=True)
class Opening:
    """One camera startup shared by every reader waiting for the session."""

    task: asyncio.Task[None]
    waiters: int = 0
    rtsp_retry_until: float = 0.0
    rtsp_retry: asyncio.Event | None = None

    async def cancel(self) -> None:
        """Finish releasing the transport before starting another session."""
        if not self.task.cancelling():
            self.task.cancel()
        await asyncio.wait((self.task,))


@dataclass(slots=True)
class Recovery:
    """Track reconnecting sources and enforce a shared delay after camera failures."""

    sources: set[bool] = field(default_factory=set)
    fast_retry_used: bool = False
    _reconnect_until: float = 0.0
    _retry_at: float = 0.0
    _error: str | None = None

    def can_play(self, now: float) -> bool:
        """Check whether another camera request is allowed."""
        return self._error is None or now >= self._retry_at

    def begin(self, now: float) -> None:
        """Keep the original failure until the delay expires."""
        if not self.can_play(now):
            raise TendStreamError(self._error)
        self._error = None
        self._retry_at = 0.0

    def forget(self, rtsp: bool) -> None:
        """Retire one endpoint without abandoning another reader's reconnect."""
        self.sources.discard(rtsp)
        if not self.sources:
            self._reconnect_until = 0.0

    def connected(self) -> None:
        """Clear the reconnect window while waiting for a decodable frame."""
        self._reconnect_until = 0.0
        self.sources.clear()

    def reconnecting(self, now: float, rtsp: bool) -> bool:
        """Track readers that join within the reconnect window."""
        if now < self._reconnect_until:
            self.sources.add(rtsp)
            return True
        self.sources.clear()
        return False

    def _pause(self, reason: str, now: float, delay: float = _RETRY_DELAY) -> str:
        self._error = f"Camera could not prepare for live video: {reason}"
        self._retry_at = now + delay
        return self._error

    def failed(self, error: Exception, now: float, *, reconnect_window: float | None = None) -> str:
        """Preserve the first error and any server-supplied retry delay."""
        message = self._error
        if message is None:
            reason = error_category(error)
            delay = _RETRY_DELAY
            if isinstance(error, TendSourceError) and error.retry_after is not None:
                reason += f" (retry after {error.retry_after:.0f}s)"
                delay = max(delay, error.retry_after)
            message = self._pause(reason, now, delay)
        if reconnect_window is not None:
            self._reconnect_until = self._retry_at + reconnect_window
        return message

    def disconnected(
        self,
        sources: set[bool],
        now: float,
        *,
        idle_timeout: float,
        stalled: bool,
        waiting_for_keyframe: bool,
    ) -> bool:
        """Allow a single immediate retry until video resumes."""
        self.sources = sources
        if self.fast_retry_used:
            self._pause("VideoEnded", now)
            if sources or stalled:
                self._reconnect_until = self._retry_at + idle_timeout
            return False
        if not stalled and not sources:
            self.fast_retry_used = waiting_for_keyframe
            return False
        self.fast_retry_used = True
        self._reconnect_until = now + idle_timeout
        return True
