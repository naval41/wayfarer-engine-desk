"""Runs INSIDE the visitor's Modal sandbox, in front of the engine (vLLM or SGLang).

Neither engine protects every route with a key (vLLM's --api-key covers only /v1/*; /metrics, /health and
others answer anyone). So the engine listens on loopback only, and this gate is the one thing on the tunnel
port: every request must carry the per-start key, and is then forwarded to the engine with streaming. If the
engine exits, the gate exits too, so the sandbox stops (and the website sees it) instead of answering 503.

Uses only packages both engines already install (starlette, uvicorn, httpx).
"""
import asyncio
import hmac
import json
import os
import subprocess
from contextlib import asynccontextmanager

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

KEY = os.environ.pop("ENGINE_API_KEY").encode()
ENGINE_CMD = json.loads(os.environ.pop("ENGINE_CMD"))   # the full command; it already binds 127.0.0.1:8001
UPSTREAM = "http://127.0.0.1:8001"
HOP = {"host", "content-length", "authorization", "connection", "accept-encoding"}
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(None, connect=5.0))
engine = subprocess.Popen(ENGINE_CMD)


async def forward(request):
    given = request.headers.get("authorization", "").encode()
    if not hmac.compare_digest(given, b"Bearer " + KEY):
        return Response("unauthorized", status_code=401)
    upstream = client.build_request(
        request.method, request.url.path, params=request.query_params,
        headers={k: v for k, v in request.headers.items() if k.lower() not in HOP},
        content=await request.body())
    try:
        resp = await client.send(upstream, stream=True)
    except httpx.TransportError:
        return Response("the engine is still starting", status_code=503)
    return StreamingResponse(resp.aiter_raw(), status_code=resp.status_code,
                             headers={k: v for k, v in resp.headers.items() if k.lower() == "content-type"},
                             background=BackgroundTask(resp.aclose))


async def watch_engine():
    while engine.poll() is None:
        await asyncio.sleep(2)
    os._exit(engine.returncode or 1)


@asynccontextmanager
async def lifespan(_app):
    task = asyncio.create_task(watch_engine())
    yield
    task.cancel()


app = Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST"])], lifespan=lifespan)

if __name__ == "__main__":
    # 0.0.0.0 inside the sandbox: the only way in is Modal's TLS tunnel, and every route here needs the key.
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning", access_log=False)
