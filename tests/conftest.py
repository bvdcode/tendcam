import asyncio
from collections.abc import AsyncGenerator, Generator
from ssl import PROTOCOL_TLS_CLIENT, SSLContext
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import TendCameraTarget, TendConfig, TendLiveStream


@pytest.fixture
def config() -> TendConfig:
    return TendConfig("test-partner", SSLContext(PROTOCOL_TLS_CLIENT))


@pytest.fixture
def open_session() -> Generator[AsyncMock, None, None]:
    with patch("tendcam.stream.TendSession.open", new_callable=AsyncMock) as opened:
        opened.return_value = MagicMock(ended=False, close=AsyncMock())
        yield opened


@pytest.fixture
async def live(open_session: AsyncMock, config: TendConfig) -> AsyncGenerator[TendLiveStream, None]:
    del open_session
    stream = TendLiveStream(
        AsyncMock(return_value=TendCameraTarget(opener_serial="door-1")),
        AsyncMock(return_value="token"),
        config=config,
    )
    try:
        yield stream
    finally:
        await asyncio.wait_for(stream.close(), 2)
