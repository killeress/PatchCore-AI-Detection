import pytest


@pytest.fixture(scope="module")
def station_client():
    """Set the ASGI connection peer on both old and new supported TestClient versions."""
    from fastapi.testclient import TestClient
    from ai_assistant.app import app

    def make_client(host="127.0.0.1"):
        async def connection(scope, receive, send):
            if scope["type"] == "http":
                scope = dict(scope, client=(host, 50000))
            await app(scope, receive, send)
        return TestClient(connection)
    return make_client
