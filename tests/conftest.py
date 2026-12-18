from ssl import PROTOCOL_TLS_CLIENT, SSLContext

import pytest

from tendcam import TendConfig


@pytest.fixture
def config() -> TendConfig:
    return TendConfig("test-partner", SSLContext(PROTOCOL_TLS_CLIENT))
