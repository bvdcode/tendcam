from collections.abc import Generator
from ssl import PROTOCOL_TLS_CLIENT, SSLContext
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tendcam import TendConfig


@pytest.fixture
def config() -> TendConfig:
    return TendConfig("test-partner", SSLContext(PROTOCOL_TLS_CLIENT))


@pytest.fixture
def open_session() -> Generator[AsyncMock, None, None]:
    with patch("tendcam.stream.TendSession.open", new_callable=AsyncMock) as opened:
        opened.return_value = MagicMock(ended=False, close=AsyncMock())
        yield opened
