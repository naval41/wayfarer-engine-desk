"""One chat turn against the visitor's engine (vLLM or SGLang): the tool loop, JSON mode, streaming, metrics.

Both engines get exactly the same requests (OpenAI chat completions, streamed, with usage), and the metrics
are measured here, in our backend, the same way for both. So the same prompt on vLLM and on SGLang can be
compared side by side.

A turn can take several requests to the engine (Session 3, section 4; Session 4, section 6):
  1. the model asks for a tool        (finish_reason "tool_calls")
  2. our code runs it and appends the result as a "tool" message
  3. the model answers from that result (streamed to the visitor)
Small models often skip the tool on their own, so when the visitor's message names a booking
reference or flight number we have not looked up yet, round 1 forces the matching tool; later
rounds use "auto", and the last allowed round uses "none" so there is always an answer.

JSON mode enforces TICKET_SCHEMA with response_format (a token mask at every step, Session 4 section 4). A masked
answer can only be JSON, so it can never be a tool call: with JSON and tools both on, the lookups run first
(forced, as above) without the schema, and only the final answer is generated under the schema.
"""
import json
import time

import httpx

from app import config, tools
from app.provision import ProvisionError, check_engine

SYSTEM_PROMPT = (
    "Help customers of Wayfarer Travel, a small travel agency, with their bookings and flights. Be friendly and "
    "brief: at most four sentences. You have tools: lookup_booking (by booking reference like TRV-1042) and flight_status (by flight "
    "number like WF212). Whenever the customer mentions a booking reference or a flight number, call the tool "
    "first and answer only from what the tool returned. Never invent booking details, times, gates or refunds. "
    "If you do not have a booking reference, ask for it."
)
MAX_ROUNDS = 3
MAX_MESSAGES = 60
MAX_CONTENT_CHARS = 4000
HISTORY_BUDGET_CHARS = 7000   # about 2k tokens, leaving room for the tools, the system prompt and the answer
MAX_ANSWER_TOKENS = 320
JSON_INSTRUCTION = (" Answer as a JSON object: intent (booking, flight, refund, payment or other), booking_ref "
                    "(or null), flight_number (or null), urgent (true or false) and reply (your answer to the customer).")
TICKET_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["booking", "flight", "refund", "payment", "other"]},
        "booking_ref": {"type": ["string", "null"]},
        "flight_number": {"type": ["string", "null"]},
        "urgent": {"type": "boolean"},
        "reply": {"type": "string"},
    },
    "required": ["intent", "booking_ref", "flight_number", "urgent", "reply"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "ticket", "schema": TICKET_SCHEMA, "strict": True}}


class ChatError(Exception):
    """User-safe text."""


def clean_history(messages) -> list[dict]:
    """Accept only the message shapes a chat produces, with size limits. The system prompt is ours."""
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ChatError("The conversation is empty or too long. Start a new chat.")
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ChatError("Bad message.")
        role = m.get("role")
        content = m.get("content") or ""
        if not isinstance(content, str) or len(content) > MAX_CONTENT_CHARS:
            raise ChatError("A message is too long (4,000 characters at most).")
        if role == "user":
            out.append({"role": "user", "content": content})
        elif role == "assistant":
            msg = {"role": "assistant", "content": content}
            calls = m.get("tool_calls")
            if calls:
                if not isinstance(calls, list) or len(calls) > 4:
                    raise ChatError("Bad tool call.")
                msg["tool_calls"] = [{"id": str(c["id"])[:64], "type": "function",
                                      "function": {"name": str(c["function"]["name"])[:64],
                                                   "arguments": str(c["function"]["arguments"])[:1000]}}
                                     for c in calls]
            out.append(msg)
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": str(m.get("tool_call_id", ""))[:64], "content": content})
        else:
            raise ChatError("Bad message role.")
    if out[-1]["role"] != "user":
        raise ChatError("The last message must be the visitor's.")
    return out


def trim(history: list[dict]) -> list[dict]:
    """Drop the oldest whole turns (a turn starts at a user message) until the history fits.
    Whole turns, so an assistant tool call is never separated from its tool results."""
    starts = [i for i, m in enumerate(history) if m["role"] == "user"]
    size = lambda msgs: sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", ""))) for m in msgs)
    for s in starts:
        if size(history[s:]) <= HISTORY_BUDGET_CHARS:
            return history[s:]
    return history[starts[-1]:]


def needs_lookup(history: list[dict]) -> bool:
    """Does the newest user message name a booking or flight we have not looked up in this chat?"""
    return bool(new_references(history))


def new_references(history: list[dict]) -> set[str]:
    asked = tools.references_in(history[-1]["content"])
    seen = set()
    for m in history:
        if m["role"] == "tool":
            seen |= tools.references_in(m["content"])
    return asked - seen


def forced_choice(history: list[dict]):
    """tool_choice for round 1 when we force a lookup. "required" lets a small model pick the wrong tool
    (it once sent a booking reference to flight_status), so when only one kind of reference is new we
    name the tool."""
    refs = new_references(history)
    kinds = {"lookup_booking" if r.startswith("TRV-") else "flight_status" for r in refs}
    if len(kinds) == 1:
        return {"type": "function", "function": {"name": kinds.pop()}}
    return "required"


async def _sse_events(lines):
    async for line in lines:
        if line.startswith("data: "):
            data = line[6:].strip()
            if data == "[DONE]":
                return
            yield json.loads(data)


async def chat_turn(url: str, api_key: str, engine: str, messages, temperature: float, use_tools: bool,
                    json_mode: bool = False, db=None, _transport=None):
    """Async generator of events for the browser: tool_call, tool_result, delta, metrics, done, error."""
    check_engine(url, api_key)
    if engine not in config.ENGINES:
        raise ChatError("Unknown engine.")
    label = config.ENGINES[engine]["label"]
    try:
        database = tools.clean_db(db)
    except tools.DatabaseError as exc:
        raise ChatError(f"The booking database is not valid: {exc}") from None
    try:
        temperature = min(max(float(temperature), 0.0), 1.5)
    except (TypeError, ValueError):
        raise ChatError("Bad temperature.") from None
    history = trim(clean_history(messages))
    added: list[dict] = []          # the messages this turn adds; the browser appends them to its history
    t_turn = time.perf_counter()
    force = use_tools and needs_lookup(history)
    # JSON mode: tools only for the forced lookups (round 1), then one answer under the schema
    rounds = (2 if force else 1) if json_mode else MAX_ROUNDS
    system = SYSTEM_PROMPT + (JSON_INSTRUCTION if json_mode else "")
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0), follow_redirects=False,
                                 transport=_transport) as http:
        for round_no in range(1, rounds + 1):
            last = round_no == rounds
            body = {"model": config.SERVED_NAME, "stream": True, "stream_options": {"include_usage": True},
                    "max_tokens": MAX_ANSWER_TOKENS, "temperature": temperature, "top_p": 0.9,
                    "messages": [{"role": "system", "content": system}] + history + added}
            if json_mode and last:
                body["response_format"] = RESPONSE_FORMAT
            elif use_tools:
                body["tools"] = tools.TOOLS
                if json_mode:
                    body["tool_choice"] = forced_choice(history)
                else:
                    body["tool_choice"] = "none" if last else (forced_choice(history) if force and round_no == 1 else "auto")

            t_req = time.perf_counter()
            t_first = t_last = None
            text, calls, usage, finish = "", {}, None, None
            async with http.stream("POST", f"{url}/v1/chat/completions", json=body, headers=headers) as resp:
                if resp.status_code != 200:
                    detail = (await resp.aread()).decode("utf-8", "replace")
                    try:
                        parsed = json.loads(detail)
                        detail = (parsed.get("error") or {}).get("message", "") if isinstance(parsed.get("error"), dict) \
                            else parsed.get("message", "") or parsed.get("detail", "") or detail
                    except Exception:  # noqa: BLE001
                        pass
                    raise ChatError(f"{label} answered {resp.status_code}: {str(detail)[:300]}")
                async for event in _sse_events(resp.aiter_lines()):
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            now = time.perf_counter()
                            t_first = t_first or now
                            t_last = now
                            text += delta["content"]
                            yield {"type": "delta", "text": delta["content"]}
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            slot["id"] = tc.get("id") or slot["id"]
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        finish = choice.get("finish_reason") or finish

            if calls and not last:
                call_list = [{"id": c["id"] or f"call_{round_no}_{i}", "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                             for i, c in sorted(calls.items())]
                added.append({"role": "assistant", "content": text, "tool_calls": call_list})
                for c in call_list:
                    yield {"type": "tool_call", "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                    result = tools.run(c["function"]["name"], c["function"]["arguments"], database)
                    yield {"type": "tool_result", "name": c["function"]["name"], "result": result}
                    added.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
                continue
            if json_mode and not last:
                continue   # the forced lookup round produced no call: go straight to the JSON answer

            added.append({"role": "assistant", "content": text})
            n = (usage or {}).get("completion_tokens") or 0
            details = (usage or {}).get("prompt_tokens_details") or {}
            decode_s = (t_last - t_first) if (t_first and t_last) else 0.0
            total_ms = round((time.perf_counter() - t_turn) * 1000)
            yield {"type": "metrics", "engine": engine,
                   "ttft_ms": round((t_first - t_turn) * 1000) if t_first else None,           # what the visitor waited
                   "ttft_final_request_ms": round((t_first - t_req) * 1000) if t_first else None,
                   "latency_ms": total_ms,                                                   # message in, last token out
                   "itl_ms": round(decode_s / (n - 1) * 1000, 1) if n > 1 and decode_s > 0 else None,
                   "tokens_per_s": round((n - 1) / decode_s, 1) if n > 1 and decode_s > 0 else None,
                   "completion_tokens": n, "prompt_tokens": (usage or {}).get("prompt_tokens"),
                   "cached_tokens": details.get("cached_tokens"),
                   "requests": round_no, "finish_reason": finish, "json_mode": json_mode, "total_ms": total_ms}
            yield {"type": "done", "messages": added}
            return
