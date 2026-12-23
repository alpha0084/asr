"""Serves the ASR playground at /playground by forwarding to its own container.

The playground (D:\\project\\indic-asr-playground) is a separate compose stack that joins
this stack's network as `asr-playground`. It does its own sign-in, so nothing here
checks credentials. If it is stopped, only /playground is affected (502).
"""
import os

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

PLAYGROUND_URL = os.getenv("PLAYGROUND_URL", "http://asr-playground:7870")

router = APIRouter(include_in_schema=False)
# No read timeout: transcription progress arrives on long-lived event streams.
_client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5), follow_redirects=False,
                            limits=httpx.Limits(max_connections=None), trust_env=False)

_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
        "trailer", "transfer-encoding", "upgrade"}
# Cookies are dropped both ways so the admin session never reaches the playground.
_DROP = _HOP | {"cookie", "set-cookie"}


def _headers(raw):
    return [(k, v) for k, v in raw if k.decode("latin-1").lower() not in _DROP]


@router.api_route("/playground", methods=["GET", "HEAD"])
@router.api_route("/playground/{path:path}",
                  methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def playground(request: Request):
    target = request.scope.get("raw_path") or request.url.path.encode()
    if request.url.query:
        target += b"?" + request.url.query.encode()
    has_body = "content-length" in request.headers or "transfer-encoding" in request.headers
    upstream = _client.build_request(
        request.method, httpx.URL(PLAYGROUND_URL).copy_with(raw_path=target),
        headers=_headers(request.headers.raw), content=request.stream() if has_body else None)
    try:
        resp = await _client.send(upstream, stream=True)
    except httpx.TransportError:
        return PlainTextResponse("The playground is not running", 502)

    async def body():
        try:
            async for chunk in resp.aiter_raw():
                yield chunk
        finally:
            await resp.aclose()

    out = StreamingResponse(body(), status_code=resp.status_code)
    out.raw_headers = _headers(resp.headers.raw)
    return out
