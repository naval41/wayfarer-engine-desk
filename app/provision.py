"""Start, check and stop the engine (vLLM or SGLang) on the visitor's own Modal account.

The visitor's Modal token is a password for their account. Rules this module keeps:
* The token is used only to build a ``modal.Client`` for the call in progress and is never stored,
  logged or put into an error message. Errors carry fixed text plus at most an exception CLASS name.
* Every sandbox is created with both ``timeout`` (hard lifetime) and ``idle_timeout``, so Modal itself
  stops the GPU even if this website disappears.
* The engine sits behind Modal's TLS tunnel and gate.py, which requires a random per-start key on every route.
"""
import asyncio
import json
import re
import secrets
import string
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import modal

from app import config

TOKEN_ID_RE = re.compile(r"^ak-[A-Za-z0-9]{8,64}$")
TOKEN_SECRET_RE = re.compile(r"^as-[A-Za-z0-9]{8,64}$")
SANDBOX_ID_RE = re.compile(r"^sb-[A-Za-z0-9]{8,64}$")
ENGINE_URL_RE = re.compile(r"^https://[a-z0-9-]{1,120}\.[a-z0-9]{1,8}\.modal\.host$")   # Modal tunnels: <id>.w.modal.host
API_KEY_RE = re.compile(r"^[A-Za-z0-9]{32,64}$")
_GONE = {"NotFoundError", "SandboxTerminatedError", "SandboxTimeoutError"}


class ProvisionError(Exception):
    """Fixed, user-safe text. Never built from a raw exception message (it could contain a token)."""


@dataclass(frozen=True)
class Engine:
    url: str
    api_key: str
    sandbox_id: str


def check_token(token_id: str, token_secret: str) -> None:
    if not (isinstance(token_id, str) and TOKEN_ID_RE.match(token_id)):
        raise ProvisionError("That does not look like a Modal token ID (it starts with ak-).")
    if not (isinstance(token_secret, str) and TOKEN_SECRET_RE.match(token_secret)):
        raise ProvisionError("That does not look like a Modal token secret (it starts with as-).")


def check_engine(url: str, api_key: str) -> None:
    """The browser hands the engine address back to us on every chat. Only Modal tunnel hosts are
    accepted, so this server cannot be used to fetch arbitrary URLs (SSRF)."""
    if not (isinstance(url, str) and ENGINE_URL_RE.match(url)):
        raise ProvisionError("Unknown engine address.")
    if not (isinstance(api_key, str) and API_KEY_RE.match(api_key)):
        raise ProvisionError("Unknown engine key.")


def _fail(what: str, exc: BaseException) -> ProvisionError:
    if type(exc).__name__ == "AuthError":
        return ProvisionError("Modal rejected the token. Check the token ID and secret.")
    return ProvisionError(f"{what} ({type(exc).__name__}).")


GATE = Path(__file__).with_name("gate.py")


def engine_command(engine: str) -> list[str]:
    """The command gate.py starts. Same model, context length and loopback port for both engines; each gets
    Qwen2.5's tool-call parser and cached-token reporting, so both answer with the same fields. The key is not
    here: the engine listens on loopback inside the sandbox and gate.py checks the key on every route."""
    if engine == "vllm":
        return ["vllm", "serve", config.BASE_MODEL, "--served-model-name", config.SERVED_NAME,
                "--host", "127.0.0.1", "--port", "8001",
                "--gpu-memory-utilization", "0.8", "--max-model-len", str(config.MAX_MODEL_LEN),
                "--max-cudagraph-capture-size", "16",             # CUDA graphs on, few sizes: a faster start
                "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
                "--enable-prompt-tokens-details"]                 # usage.prompt_tokens_details.cached_tokens
    if engine == "sglang":
        return ["python", "-m", "sglang.launch_server", "--model-path", config.BASE_MODEL,
                "--served-model-name", config.SERVED_NAME, "--host", "127.0.0.1", "--port", "8001",
                "--mem-fraction-static", "0.7", "--context-length", str(config.MAX_MODEL_LEN),
                "--chunked-prefill-size", "2048",
                "--enable-cache-report",                          # usage.prompt_tokens_details.cached_tokens
                "--tool-call-parser", "qwen25",
                "--attention-backend", "flashinfer", "--sampling-backend", "pytorch",   # the Session 4 T4 settings
                "--cuda-graph-max-bs-decode", "16"]                      # CUDA graphs on, like vLLM, so decode is comparable
    raise ProvisionError("Unknown engine.")


def engine_image(engine: str) -> modal.Image:
    if engine == "vllm":
        image = modal.Image.debian_slim(python_version="3.12").pip_install(f"vllm=={config.ENGINES['vllm']['version']}")
    elif engine == "sglang":
        # CUDA devel base: SGLang's FlashInfer compiles its kernels with nvcc at startup (Session 2 lab)
        image = (modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu22.04", add_python="3.12")
                 .apt_install("libnuma1").env({"CUDA_HOME": "/usr/local/cuda"})
                 .pip_install(f"sglang=={config.ENGINES['sglang']['version']}"))
    else:
        raise ProvisionError("Unknown engine.")
    return image.add_local_file(GATE, "/root/gate.py")


def _new_api_key() -> str:
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(43))


def _create(token_id: str, token_secret: str, gpu: str, engine: str, api_key: str):
    """The only place a sandbox is created; both timeouts are always set."""
    client = modal.Client.from_credentials(token_id, token_secret)
    app = modal.App.lookup(config.MODAL_APP_NAME, client=client, create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "python", "/root/gate.py", app=app, image=engine_image(engine), gpu=gpu,
        env={"ENGINE_API_KEY": api_key, "ENGINE_CMD": json.dumps(engine_command(engine))},   # env, not argv: stays out of logs
        timeout=config.MAX_LIFETIME_S, idle_timeout=config.IDLE_TIMEOUT_S,
        encrypted_ports=[config.ENGINE_PORT], client=client,
    )
    url = sandbox.tunnels()[config.ENGINE_PORT].url.rstrip("/")
    return sandbox, url


async def probe(http: httpx.AsyncClient, url: str, api_key: str) -> list[str] | None:
    """The served model names once the engine answers, else None."""
    try:
        r = await http.get(f"{url}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
        if r.status_code != 200:
            return None
        return [m["id"] for m in r.json()["data"]]
    except Exception:  # noqa: BLE001 - not up yet
        return None


async def warm_up(http: httpx.AsyncClient, url: str, api_key: str) -> None:
    """Send the real request shapes (system prompt + tools, a tool call, the JSON schema) twice each, so the kernels,
    CUDA graphs and grammar compiler are ready before the visitor's first measured reply. On the T4 SGLang's first two
    requests took about 10.6 s to the first token, the third 0.9 s."""
    from app import engine, tools   # here, not at the top: both modules import this one
    system = {"role": "system", "content": engine.SYSTEM_PROMPT}
    shapes = [
        {"messages": [system, {"role": "user", "content": "Hello, what can you help me with?"}], "max_tokens": 24,
         "tools": tools.TOOLS, "tool_choice": "auto"},
        {"messages": [system, {"role": "user", "content": "Where is booking TRV-1042?"}], "max_tokens": 32,
         "tools": tools.TOOLS, "tool_choice": {"type": "function", "function": {"name": "lookup_booking"}}},
        {"messages": [{"role": "system", "content": engine.SYSTEM_PROMPT + engine.JSON_INSTRUCTION},
                      {"role": "user", "content": "Is flight WF405 on time?"}], "max_tokens": 48,
         "response_format": engine.RESPONSE_FORMAT},
    ]
    for _ in range(2):
        for body in shapes:
            try:
                await http.post(f"{url}/v1/chat/completions", json={**body, "model": config.SERVED_NAME, "temperature": 0},
                                headers={"Authorization": f"Bearer {api_key}"}, timeout=120)
            except Exception:  # noqa: BLE001 - a failed warm-up only means the first reply is slower
                pass


async def start(token_id: str, token_secret: str, gpu: str, engine: str = config.DEFAULT_ENGINE):
    """Async generator of progress events: stage / sandbox / ready / error. Stops the sandbox on failure."""
    check_token(token_id, token_secret)
    if gpu not in config.GPUS:
        raise ProvisionError("Unknown GPU type.")
    if engine not in config.ENGINES:
        raise ProvisionError("Unknown engine.")
    label = config.ENGINES[engine]["label"]
    api_key = _new_api_key()
    t0 = time.monotonic()
    yield {"type": "stage", "stage": f"building the {label} image and asking Modal for a GPU "
                                    "(the first start of each engine on an account takes several minutes)"}
    task = asyncio.ensure_future(asyncio.to_thread(_create, token_id, token_secret, gpu, engine, api_key))
    while not task.done():
        await asyncio.wait([task], timeout=10)
        if not task.done():
            yield {"type": "tick", "elapsed_s": round(time.monotonic() - t0)}
    try:
        sandbox, url = task.result()
    except Exception as exc:  # noqa: BLE001
        raise _fail("Could not start the GPU sandbox", exc) from None
    if not ENGINE_URL_RE.match(url):
        await asyncio.to_thread(_terminate_quietly, sandbox)
        raise ProvisionError("Modal returned an unexpected tunnel address.")
    # The browser needs this immediately, so it can stop the GPU even if the page reloads mid-start.
    yield {"type": "sandbox", "sandbox_id": sandbox.object_id, "url": url, "api_key": api_key, "gpu": gpu,
           "engine": engine}
    yield {"type": "stage", "stage": f"downloading the model and starting {label}"}
    deadline = time.monotonic() + config.READY_TIMEOUT_S
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0), follow_redirects=False) as http:
        while True:
            models = await probe(http, url, api_key)
            if models:
                yield {"type": "stage", "stage": f"{label} is up; warming it up (six requests, so the first reply is not paying for compilation)"}
                await warm_up(http, url, api_key)
                yield {"type": "ready", "models": models, "engine": engine, "elapsed_s": round(time.monotonic() - t0)}
                return
            exited = await asyncio.to_thread(_exited, sandbox)
            if exited or time.monotonic() > deadline:
                await asyncio.to_thread(_terminate_quietly, sandbox)
                raise ProvisionError(f"{label} stopped before it was ready. The GPU was shut down; please try again."
                                     if exited else f"{label} did not become ready in time. The GPU was shut down.")
            yield {"type": "tick", "elapsed_s": round(time.monotonic() - t0)}
            await asyncio.sleep(5)


def _exited(sandbox) -> bool:
    try:
        return sandbox.poll() is not None
    except Exception:  # noqa: BLE001
        return False


def _terminate_quietly(sandbox) -> None:
    try:
        sandbox.terminate()
    except Exception:  # noqa: BLE001
        pass


async def stop(token_id: str, token_secret: str, sandbox_id: str) -> None:
    check_token(token_id, token_secret)
    if not (isinstance(sandbox_id, str) and SANDBOX_ID_RE.match(sandbox_id)):
        raise ProvisionError("Unknown sandbox.")

    def kill() -> None:
        client = modal.Client.from_credentials(token_id, token_secret)
        modal.Sandbox.from_id(sandbox_id, client=client).terminate()

    try:
        await asyncio.to_thread(kill)
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ in _GONE:
            return
        raise _fail("Could not stop the GPU; check the Modal dashboard", exc) from None


async def status(url: str, api_key: str) -> list[str] | None:
    """Is a previously started server still answering? Needs no Modal token."""
    check_engine(url, api_key)
    async with httpx.AsyncClient(timeout=httpx.Timeout(8.0), follow_redirects=False) as http:
        return await probe(http, url, api_key)
