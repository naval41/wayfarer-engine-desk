"""Wayfarer engine desk: one chat website for vLLM and SGLang. Stateless: no database, no files, no sessions.

The visitor's browser keeps everything: the Modal token (sessionStorage, or localStorage if they ask us to
remember it), the engine address and key, the conversation, the comparison results and the visitor's own
booking database (sent with every chat, checked here, never stored). Each request brings what it needs; the
Modal token is only sent with start and stop, used in memory for that call, and never logged or stored.
"""
import json
import logging
import time
from collections import defaultdict, deque
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import config, engine, provision, tools

log = logging.getLogger("engine-desk")
STATIC = Path(__file__).resolve().parent.parent / "static"
app = FastAPI(title="Wayfarer engine desk", docs_url=None, redoc_url=None, openapi_url=None)

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
LIMITS = {"/api/start": (6, 600), "/api/stop": (30, 600), "/api/chat": (60, 60), "/api/status": (60, 60)}
_hits: dict[tuple[str, str], deque] = defaultdict(deque)


def client_ip(request: Request) -> str:
    if config.TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[-1].strip()   # right-most: the address our proxy saw
    return request.client.host if request.client else "?"


def rate_limited(request: Request) -> bool:
    rule = LIMITS.get(request.url.path)
    if not rule:
        return False
    count, window = rule
    q = _hits[(request.url.path, client_ip(request))]
    now = time.monotonic()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= count:
        return True
    q.append(now)
    return False


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is None or not length.isdigit() or int(length) > config.MAX_BODY_BYTES:
            return JSONResponse({"error": "Request too large or without a length."}, status_code=413)
        if rate_limited(request):
            return JSONResponse({"error": "Too many requests, please wait a minute."}, status_code=429)
    try:
        response = await call_next(request)
    except Exception as exc:  # noqa: BLE001 - never echo or log the message, it could hold a token
        log.error("unhandled %s on %s", type(exc).__name__, request.url.path)
        response = JSONResponse({"error": "Something went wrong on our side."}, status_code=500)
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


async def body(request: Request) -> dict:
    try:
        data = json.loads(await request.body())
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def ndjson(events):
    async def gen():
        try:
            async for event in events:
                yield json.dumps(event) + "\n"
        except (provision.ProvisionError, engine.ChatError) as exc:
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
        except Exception as exc:  # noqa: BLE001
            log.error("stream failed: %s", type(exc).__name__)
            yield json.dumps({"type": "error", "message": f"The request failed ({type(exc).__name__})."}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    return {"ok": True}


@app.get("/api/config")
async def get_config():
    return {"gpus": config.GPUS, "default_gpu": config.DEFAULT_GPU, "model": config.SERVED_NAME,
            "model_repo": config.BASE_MODEL, "engines": config.ENGINES, "default_engine": config.DEFAULT_ENGINE,
            "default_db": tools.DEFAULT_DB, "json_schema": engine.TICKET_SCHEMA,
            "max_lifetime_s": config.MAX_LIFETIME_S, "idle_timeout_s": config.IDLE_TIMEOUT_S,
            "browser_idle_stop_s": config.BROWSER_IDLE_STOP_S}


@app.post("/api/start")
async def start(request: Request):
    data = await body(request)
    return ndjson(provision.start(data.get("token_id", ""), data.get("token_secret", ""),
                                  data.get("gpu", config.DEFAULT_GPU), data.get("engine", config.DEFAULT_ENGINE)))


@app.post("/api/stop")
async def stop(request: Request):
    data = await body(request)
    try:
        await provision.stop(data.get("token_id", ""), data.get("token_secret", ""), data.get("sandbox_id", ""))
    except provision.ProvisionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return {"stopped": True}


@app.post("/api/status")
async def status(request: Request):
    data = await body(request)
    try:
        models = await provision.status(data.get("url", ""), data.get("api_key", ""))
    except provision.ProvisionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return {"ready": bool(models), "models": models or []}


@app.post("/api/chat")
async def chat(request: Request):
    data = await body(request)
    engine_info = data.get("engine") or {}

    async def events():
        async for e in engine.chat_turn(engine_info.get("url", ""), engine_info.get("api_key", ""),
                                        engine_info.get("engine", ""), data.get("messages"),
                                        data.get("temperature", 0.3), bool(data.get("use_tools", True)),
                                        bool(data.get("json_mode", False)), data.get("db")):
            yield e
    return ndjson(events())


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=config.BIND_HOST, port=config.BIND_PORT, proxy_headers=False, server_header=False)
