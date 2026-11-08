"""Shared constants and a tiny JSON-over-HTTP client (stdlib only)."""

from __future__ import annotations

import http.client
import json
import os
import socket
import urllib.error
import urllib.request

DEFAULT_HUB = os.environ.get("JARVIS_HUB", "http://127.0.0.1:8765")
TOKEN_ENV = "JARVIS_TOKEN"
TOKEN_HEADER = "X-Jarvis-Token"

# A device is considered online if it has checked in within this window.
HEARTBEAT_SECONDS = 20
ONLINE_GRACE_SECONDS = 55

# Long-poll hold time. Kept under typical proxy/idle timeouts.
POLL_HOLD_SECONDS = 25

PROTOCOL_VERSION = 1


class HubError(RuntimeError):
    """Any failure talking to the hub."""


def token() -> str:
    return os.environ.get(TOKEN_ENV, "")


def default_device_name() -> str:
    name = socket.gethostname().split(".")[0]
    return name or "unknown"


def call(hub: str, path: str, payload: dict | None = None, *,
         method: str | None = None, timeout: float = 30.0,
         auth: str | None = None) -> dict:
    """POST (or GET) JSON to the hub and return the decoded reply."""
    url = f"{hub.rstrip('/')}{path}"
    data = None
    headers = {"Accept": "application/json"}
    secret = auth if auth is not None else token()
    if secret:
        headers[TOKEN_HEADER] = secret
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method or ("POST" if data else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode() or "{}"
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode()[:300]
        except Exception:
            pass
        raise HubError(f"hub {exc.code} on {path}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise HubError(f"cannot reach hub at {hub}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise HubError(f"hub timed out on {path}") from exc
    except (http.client.HTTPException, ConnectionError, OSError) as exc:
        # the hub restarting mid-long-poll surfaces here (RemoteDisconnected),
        # and a client must treat it as "retry", not "crash the thread"
        raise HubError(f"connection to hub lost on {path}: {exc}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise HubError(f"hub returned non-JSON on {path}: {body[:200]}") from exc
