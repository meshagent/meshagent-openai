"""Exchange server credentials before exposing a realtime connection to a client."""

import json
import time
from typing import Literal
from urllib.parse import urlencode, urlsplit, urlunsplit

import aiohttp

from meshagent.agents.adapter import LLMRealtimeConnectionInfo
from meshagent.api import RoomException
from meshagent.api.http import new_client_session


async def create_client_connection(
    *,
    base_url: str,
    headers: dict[str, str],
    protocol: Literal["websocket", "webrtc"],
    model: str,
) -> LLMRealtimeConnectionInfo:
    base = urlsplit(base_url)
    if (
        base.scheme not in {"http", "https"}
        or not base.hostname
        or base.username is not None
        or base.password is not None
        or base.query
        or base.fragment
    ):
        raise RoomException(
            "Realtime client credentials require a base URL without credentials, query parameters or fragments"
        )
    path = base.path.rstrip("/")
    meshagent = path.endswith("/openai/v1")
    if meshagent:
        root = path.removesuffix("/openai/v1") + "/llm/realtime"
        issue_path = root + "/credentials"
        connection_path = root + "/" + protocol
        query = ""
        payload = {"protocol": protocol, "model": model}
    else:
        issue_path = path + "/realtime/client_secrets"
        connection_path = path + (
            "/realtime" if protocol == "websocket" else "/realtime/calls"
        )
        query = urlencode({"model": model})
        payload = {
            "expires_after": {"anchor": "created_at", "seconds": 60},
            "session": {"type": "realtime", "model": model},
        }
    issue_url = urlunsplit((base.scheme, base.netloc, issue_path, "", ""))
    try:
        async with new_client_session(
            timeout=aiohttp.ClientTimeout(total=30)
        ) as session:
            async with session.post(
                issue_url, headers=headers, json=payload, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise RoomException(
                        "Unable to issue short-lived realtime client credentials; update the proxy or use a provider supporting realtime client secrets"
                    )
                body = bytearray()
                async for chunk in response.content.iter_chunked(8192):
                    if len(body) + len(chunk) > 65536:
                        raise ValueError("response too large")
                    body.extend(chunk)
                result = json.loads(body)
    except (aiohttp.ClientError, TimeoutError, ValueError) as error:
        raise RoomException(
            "Unable to issue short-lived realtime client credentials"
        ) from error
    value = result.get("value") if isinstance(result, dict) else None
    expires_at = result.get("expires_at") if isinstance(result, dict) else None
    if (
        not isinstance(value, str)
        or not value.startswith("mrt1." if meshagent else "ek_")
        or len(value) > 65536
        or not isinstance(expires_at, int)
        or isinstance(expires_at, bool)
        or not time.time() < expires_at <= time.time() + 90
    ):
        raise RoomException("Invalid short-lived realtime client credential response")
    scheme = (
        ("wss" if base.scheme == "https" else "ws")
        if protocol == "websocket"
        else base.scheme
    )
    return LLMRealtimeConnectionInfo(
        protocol=protocol,
        url=urlunsplit((scheme, base.netloc, connection_path, query, "")),
        headers={"Authorization": f"Bearer {value}"},
        web_only_protocol=None,
    )
