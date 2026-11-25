import json
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

import pytest
from aiohttp import web
from openai import AsyncOpenAI

from meshagent.agents.messages import AgentRealtimeConnectionInfo, ThreadStarted
from meshagent.api import RoomException
from meshagent.openai.tools.realtime_adapter import OpenAIRealtimeAdapter


@asynccontextmanager
async def issuer(payload=None, status=200):
    requests = []

    async def issue(request):
        requests.append((request.path, dict(request.headers), await request.json()))
        return web.json_response(
            {"value": "mrt1.opaque", "expires_at": int(time.time()) + 60}
            if payload is None
            else payload,
            status=status,
        )

    app = web.Application()
    app.router.add_post("/{path:.*}", issue)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}", requests
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["websocket", "webrtc"])
async def test_client_connection_exchanges_credentials_without_serializing_them(
    protocol,
):
    async with issuer() as (url, requests):
        async with AsyncOpenAI(
            api_key="agent-secret",
            base_url=f"{url}/openai/v1",
            default_headers={
                "X-Custom-Secret": "custom-secret",
                "Meshagent-Project-Id": "project",
            },
        ) as client:
            adapter = OpenAIRealtimeAdapter(client=client)
            connection = await adapter.create_realtime_connection(
                protocol=protocol,
                model="gpt-realtime",
                llm_authorization_token="delegation-secret",
            )
            event = ThreadStarted(
                type="meshagent.agent.thread.started",
                source_message_id="start-1",
                thread_id="thread-1",
                realtime_connection=AgentRealtimeConnectionInfo(**asdict(connection)),
            )
            serialized = event.model_dump_json()
            for secret in ["agent-secret", "custom-secret", "delegation-secret"]:
                assert secret not in serialized
            assert connection.headers == {"Authorization": "Bearer mrt1.opaque"}
            assert requests[0][0] == "/llm/realtime/credentials"
            assert requests[0][2] == {"protocol": protocol, "model": "gpt-realtime"}
            assert requests[0][1]["Authorization"] == "Bearer agent-secret"
            assert requests[0][1]["Meshagent-Llm-Delegation"] == "delegation-secret"
            assert connection.url.endswith(f"/llm/realtime/{protocol}")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["websocket", "webrtc"])
async def test_direct_provider_uses_ephemeral_client_secrets(protocol):
    async with issuer(
        {"value": "ek_ephemeral", "expires_at": int(time.time()) + 60}
    ) as (url, requests):
        adapter = OpenAIRealtimeAdapter(base_url=f"{url}/v1", api_key="provider-secret")
        connection = await adapter.create_realtime_connection(
            protocol=protocol, model="gpt-realtime"
        )
        assert connection.headers == {"Authorization": "Bearer ek_ephemeral"}
        assert requests[0][0] == "/v1/realtime/client_secrets"
        assert requests[0][2] == {
            "expires_after": {"anchor": "created_at", "seconds": 60},
            "session": {"type": "realtime", "model": "gpt-realtime"},
        }
        assert "model=gpt-realtime" in connection.url
        assert "provider-secret" not in json.dumps(asdict(connection))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,payload",
    [
        (403, {}),
        (302, {}),
        (200, {}),
        (200, []),
        (200, {"value": "agent-secret", "expires_at": 1}),
        (200, {"value": "mrt1.opaque", "expires_at": 1}),
        (200, {"value": "mrt1.opaque", "expires_at": 4102444800}),
    ],
)
async def test_client_issuance_never_falls_back_to_agent_token(status, payload):
    async with issuer(payload, status) as (url, requests):
        adapter = OpenAIRealtimeAdapter(
            base_url=f"{url}/openai/v1", api_key="agent-secret"
        )
        with pytest.raises(RoomException) as error:
            await adapter.create_realtime_connection(protocol="webrtc")
        assert "agent-secret" not in str(error.value)
        assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suffix", ["?key=secret", "#secret", "?model=other&model=allowed"]
)
async def test_client_issuance_rejects_secrets_in_base_url(suffix):
    async with issuer() as (url, requests):
        adapter = OpenAIRealtimeAdapter(
            base_url=f"{url}/openai/v1{suffix}", api_key="agent-secret"
        )
        with pytest.raises(RoomException):
            await adapter.create_realtime_connection(protocol="websocket")
        assert requests == []


def test_server_owned_websocket_preserves_credentials_and_delegation():
    client = AsyncOpenAI(
        api_key="server-owned-secret", base_url="https://example.test/v1"
    )
    adapter = OpenAIRealtimeAdapter(client=client)
    headers = adapter._websocket_headers(
        openai=client, extra_headers={"Meshagent-Llm-Delegation": "delegation-secret"}
    )
    assert headers["Authorization"] == "Bearer server-owned-secret"
    assert headers["Meshagent-Llm-Delegation"] == "delegation-secret"
