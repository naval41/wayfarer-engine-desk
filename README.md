# Wayfarer engine desk

One travel help-desk chat, served by **vLLM or SGLang on the visitor's own Modal GPU**. The visitor pastes their Modal
token and picks an engine; the site starts a GPU in *their* account with that engine and shows the progress until it is
ready. The assistant looks up bookings and flights with tool calls, can answer in a fixed JSON schema, and every reply
shows its time to first token, latency and throughput, measured the same way for both engines. A comparison table runs
the same prompt on each engine and puts the numbers side by side.

Built for Assignment 6 of the *vLLM & SGLang Engineering* course (after Session 4). Model: `Qwen/Qwen2.5-1.5B-Instruct`.

## What it does

| Requirement | How |
|---|---|
| The visitor picks the engine | vLLM 0.33.0 or SGLang 0.5.23, same model, same context length (4,096), CUDA graphs on for both. Switching stops the running GPU first, then starts the other engine on the same GPU type |
| Only the visitor's Modal token | `modal.Client.from_credentials(visitor's token)` creates a `modal.Sandbox` in the visitor's account when they press Start; nothing runs before that, and the site has no token of its own |
| Server-ready progress | `/api/start` streams stages and elapsed time until `/v1/models` answers, then sends three warm-up requests (text, tool call, JSON) so the first measured reply is not paying for compilation |
| Tool calls on or off | `lookup_booking(booking_ref)` and `flight_status(flight_number)` run in the backend. vLLM reads Qwen's calls with the `hermes` parser, SGLang with `qwen25`. A message that names a new booking or flight forces that tool in round 1, then `auto`, and the last round `none` |
| JSON output on or off | `response_format: json_schema` with a ticket schema (intent, booking_ref, flight_number, urgent, reply), enforced by each engine's grammar mask. With tools on too, the lookups run first and only the final answer is generated under the schema |
| Temperature | a slider, 0 to 1.2 |
| An editable database | the booking and flight records live in the visitor's tab, are sent with every message, and are checked and size-limited by the server; change a gate or a status and ask again |
| Metrics per reply | time to first token (from our server receiving the message, tool rounds included), latency (to the last token), throughput (answer tokens per second while streaming), token counts, cached prompt tokens, number of requests |
| Side-by-side comparison | each prompt runs 3 times as a fresh one-message chat at temperature 0; the table shows the median per engine and marks the better value |
| Stop and auto-stop | Stop GPU terminates the sandbox; the page stops it after 10 min without a message; Modal stops it after 15 min with no traffic (tab closed) and always after 60 min |

## Fair measurement

Both engines get byte-for-byte the same requests (OpenAI chat completions, streamed, `stream_options.include_usage`),
and the timings are taken in one place, `app/engine.py`, from the same stream events. The network path (our server to
the visitor's Modal tunnel) is the same for both. Both engines keep their prefix cache on (vLLM's automatic prefix
caching, SGLang's radix cache), and both report `prompt_tokens_details.cached_tokens`.

## How the Modal token is kept safe

* The token lives only in the visitor's browser: `sessionStorage` (this tab), or `localStorage` if they tick *Remember*.
* It is sent over HTTPS only with *start* and *stop*. The server uses it in memory to create a `modal.Client` for that one
  call and passes it to nothing else. It is never written to a log, file or database. There is no database; the server is stateless.
* Errors shown to the visitor are fixed text plus at most an exception class name, never a raw SDK message (which could
  contain the token). A test feeds an error containing the token through the whole stack and checks it appears nowhere.
* Chat requests never carry the Modal token, only the address and key of the visitor's own engine. The backend accepts
  only Modal tunnel addresses (`*.modal.host`), so it cannot be used to fetch other URLs.
* Inside the sandbox the engine listens on loopback only; `gate.py` is the only thing on the tunnel port and requires a
  random per-start key on every route (vLLM's own `--api-key` leaves `/metrics` and others open).
* A strict Content-Security-Policy (scripts only from this site), model output inserted as text and never as HTML, no third-party
  scripts or fonts, rate limits and a body size limit.

Visitors should still create a fresh token for the visit, keep a low Modal spending limit, and delete the token afterwards.

## Run it locally

```bash
uv sync
uv run python -m app.main          # http://127.0.0.1:8765
uv run pytest -q
```

## Deploy on Railway

New project, then *Deploy from GitHub repo*. Railway reads `railway.toml` and builds the `Dockerfile`. Set these variables:

| Variable | Value | Why |
|---|---|---|
| `TD_BIND_HOST` | `0.0.0.0` | Railway's proxy must reach the container; the code's default is `127.0.0.1` |
| `TD_TRUST_PROXY` | `true` | rate limits use the client address from Railway's `X-Forwarded-For` |

Then *Settings, Networking, Generate Domain*. No secrets are needed on the server: it never uses a Modal token of its own.

## Layout

```
app/config.py     model, engines, GPUs, timeouts
app/provision.py  start / stop / status of the engine sandbox on the visitor's Modal account (both engines)
app/gate.py       runs inside the sandbox: the key check in front of the engine
app/engine.py     one chat turn: tool loop, JSON mode, streaming, metrics
app/tools.py      lookup_booking, flight_status, the default database and its checks
app/main.py       FastAPI routes, security headers, rate limits
static/           the page (plain HTML, CSS and JavaScript)
tests/            pytest, with fake engines
```
