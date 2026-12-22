// Wayfarer engine desk, browser side. Everything the visitor owns stays here: the Modal token,
// the engine address and key, the conversation, the comparison table and the booking database.
// Model text is only ever inserted with textContent, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const store = {
  token() {
    const raw = sessionStorage.getItem("ed.token") || localStorage.getItem("ed.token");
    return raw ? JSON.parse(raw) : null;
  },
  saveToken(t, remember) {
    sessionStorage.setItem("ed.token", JSON.stringify(t));
    if (remember) localStorage.setItem("ed.token", JSON.stringify(t));
    else localStorage.removeItem("ed.token");
  },
  get(key, fallback) { const raw = sessionStorage.getItem("ed." + key); return raw ? JSON.parse(raw) : fallback; },
  set(key, value) { value == null ? sessionStorage.removeItem("ed." + key) : sessionStorage.setItem("ed." + key, JSON.stringify(value)); },
  engine() { return this.get("engine", null); },
  saveEngine(e) { this.set("engine", e); },
};

const EXAMPLES = [
  "Hi, where is my booking TRV-1042?",
  "Is flight WF405 on time?",
  "My trip TRV-2077 was cancelled. What happens now?",
  "I have not paid for TRV-4588 yet. Is it still safe?",
];
const RUNS = 3;              // comparison runs per prompt; the table shows the median
const COMPARE_TEMPERATURE = 0;

let cfg = null;
let history = [];            // OpenAI-format messages, including tool calls and tool results
let busy = false;
let lastActivity = Date.now();

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
const label = (engine) => (cfg.engines[engine] || {}).label || engine;
const other = (engine) => (engine === "vllm" ? "sglang" : "vllm");
function setPill(text, kind) { const p = $("pill"); p.textContent = text; p.className = "pill " + kind; }
function showError(id, msg) { const n = $(id); n.textContent = msg; n.hidden = !msg; }
function fmtTime(s) { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
function db() { return store.get("db", cfg.default_db); }

async function postJSON(path, data) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(out.error || `HTTP ${r.status}`);
  return out;
}

// Read a newline-delimited JSON stream, calling onEvent for every event.
async function stream(path, data, onEvent) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
  if (!r.ok || !r.body) {
    const out = await r.json().catch(() => ({}));
    throw new Error(out.error || `HTTP ${r.status}`);
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (line) onEvent(JSON.parse(line));
    }
  }
}

// ---------------------------------------------------------------- start / stop / switch
function chosenEngine() { const r = document.querySelector('input[name="engine"]:checked'); return r ? r.value : cfg.default_engine; }

async function startServer(engine) {
  const token = store.token();
  showError("connect-error", "");
  $("connect").hidden = false;
  $("chat").hidden = true;
  $("compare").hidden = true;
  $("db-card").hidden = true;
  $("start").disabled = true;
  $("progress").hidden = false;
  $("stage").textContent = "";
  $("elapsed").textContent = "";
  setPill(`${label(engine)} starting…`, "busy");
  let ready = false;
  let partial = null;
  try {
    await stream("/api/start", { token_id: token.id, token_secret: token.secret, gpu: $("gpu").value, engine }, (e) => {
      if (e.type === "stage") $("stage").textContent = e.stage;
      if (e.type === "tick") $("elapsed").textContent = `${fmtTime(e.elapsed_s)} elapsed`;
      if (e.type === "sandbox") {
        partial = { url: e.url, api_key: e.api_key, sandbox_id: e.sandbox_id, gpu: e.gpu, engine: e.engine, started_at: Date.now() };
        store.saveEngine(partial);       // so Stop works even if the page reloads before the engine is ready
        $("stop").hidden = false;
      }
      if (e.type === "ready") {
        ready = true;
        partial.ready_after_s = e.elapsed_s;
        store.saveEngine(partial);
        $("elapsed").textContent = `ready after ${fmtTime(e.elapsed_s)}`;
      }
      if (e.type === "error") throw new Error(e.message);
    });
    if (!ready) throw new Error("The start was interrupted. If a GPU started, press Stop GPU.");
    enterChat();
  } catch (err) {
    showError("connect-error", err.message);
    setPill(store.engine() ? "GPU starting or failed" : "GPU stopped", store.engine() ? "busy" : "off");
  } finally {
    $("start").disabled = false;
  }
}

function onStartSubmit(ev) {
  ev.preventDefault();
  store.saveToken({ id: $("token-id").value.trim(), secret: $("token-secret").value.trim() }, $("remember").checked);
  startServer(chosenEngine());
}

// Stop the running GPU. Returns true when it is stopped (or there was none).
async function stopGpu(reason, { quiet = false } = {}) {
  const eng = store.engine();
  const token = store.token();
  if (!eng) { if (!quiet) leaveChat(reason); return true; }
  if (!token) {
    alert("The token is no longer in this tab, so the page cannot stop the GPU. Stop it in the Modal dashboard " +
          "(it also stops by itself after " + fmtTime(cfg.idle_timeout_s) + " without activity).");
    return false;
  }
  $("stop").disabled = true;
  try {
    await postJSON("/api/stop", { token_id: token.id, token_secret: token.secret, sandbox_id: eng.sandbox_id });
    store.saveEngine(null);
    if (!quiet) leaveChat(reason || "GPU stopped.");
    return true;
  } catch (err) {
    alert(err.message);
    return false;
  } finally {
    $("stop").disabled = false;
  }
}

async function switchEngine() {
  const eng = store.engine();
  if (!eng || busy) return;
  const next = other(eng.engine);
  if (!confirm(`Stop ${label(eng.engine)} and start ${label(next)} on a new ${eng.gpu}? ` +
               "The chat and the comparison table are kept.")) return;
  if (await stopGpu(null, { quiet: true })) {
    const radio = document.querySelector(`input[name="engine"][value="${next}"]`);
    if (radio) radio.checked = true;
    $("gpu").value = eng.gpu;   // the same GPU type, so the comparison is fair
    startServer(next);
  }
}

function enterChat() {
  const eng = store.engine();
  $("connect").hidden = true;
  $("chat").hidden = false;
  $("compare").hidden = false;
  $("db-card").hidden = false;
  $("stop").hidden = false;
  setPill(`${label(eng.engine)} ready on ${eng.gpu}`, "on");
  $("engine-badge").textContent = `${label(eng.engine)} ${cfg.engines[eng.engine].version} on ${eng.gpu}`;
  $("engine-badge").className = "badge " + eng.engine;
  $("switch").textContent = `Switch to ${label(other(eng.engine))}`;
  $("switch-name").textContent = `Switch to ${label(other(eng.engine))}`;
  lastActivity = Date.now();
  renderHistory();
  renderCompare();
  $("input").focus();
}

function leaveChat(message) {
  $("chat").hidden = true;
  $("compare").hidden = true;
  $("db-card").hidden = true;
  $("connect").hidden = false;
  $("progress").hidden = true;
  $("stop").hidden = true;
  $("countdown").hidden = true;
  setPill("GPU stopped", "off");
  if (message) showError("connect-error", message);
}

// Every 5 s: stop the GPU after cfg.browser_idle_stop_s without a message, and show the countdowns.
function watchdog() {
  const eng = store.engine();
  if (!eng || $("chat").hidden) return;
  const idleLeft = cfg.browser_idle_stop_s - (Date.now() - lastActivity) / 1000;
  const lifeLeft = cfg.max_lifetime_s - (Date.now() - eng.started_at) / 1000;
  $("countdown").hidden = false;
  $("countdown").textContent = `auto-stop in ${fmtTime(Math.min(idleLeft, lifeLeft))}`;
  if (idleLeft <= 0 && !busy) stopGpu(`The GPU was stopped after ${fmtTime(cfg.browser_idle_stop_s)} without a message.`);
  else if (lifeLeft <= 0) { store.saveEngine(null); leaveChat("The GPU reached its maximum lifetime and was stopped by Modal."); }
}

// ---------------------------------------------------------------- one turn (chat and comparison share it)
async function runTurn(messages, settings, handlers = {}) {
  const eng = store.engine();
  let metrics = null, added = null;
  await stream("/api/chat", {
    engine: { url: eng.url, api_key: eng.api_key, engine: eng.engine }, messages, db: db(),
    temperature: settings.temperature, use_tools: settings.tools, json_mode: settings.json,
  }, (e) => {
    if (e.type === "error") throw new Error(e.message);
    if (e.type === "metrics") metrics = e;
    if (e.type === "done") added = e.messages;
    if (handlers[e.type]) handlers[e.type](e);
  });
  if (!metrics || !added) throw new Error("The answer was cut off.");
  return { metrics, added };
}

async function engineGone() {
  const eng = store.engine();
  if (!eng) return true;
  const st = await postJSON("/api/status", { url: eng.url, api_key: eng.api_key }).catch(() => ({ ready: false }));
  if (!st.ready) { store.saveEngine(null); leaveChat("The GPU is no longer running (stopped or timed out). Start it again."); }
  return !st.ready;
}

// ---------------------------------------------------------------- chat
function chatSettings() {
  return { tools: $("use-tools").checked, json: $("json-mode").checked, temperature: parseFloat($("temperature").value) };
}

function bubble(role, text) {
  const wrap = el("div", "msg " + role);
  const body = el("div", "text", text);
  wrap.append(body);
  $("messages").append(wrap);
  wrap.scrollIntoView({ block: "end" });
  return { wrap, body };
}

function toolBox(parent, name, args) {
  const d = el("details", "tool");
  d.append(el("summary", null, `🔧 called ${name}(${args})`));
  parent.insertBefore(d, parent.lastChild);
  return d;
}

function prettyJSON(text) { try { return JSON.stringify(JSON.parse(text), null, 2); } catch { return null; } }

function metricsLine(m, gpu) {
  const cached = m.cached_tokens == null ? "" : ` · ${m.cached_tokens} of ${m.prompt_tokens} prompt tokens cached`;
  const parts = [
    `${label(m.engine)} on ${gpu}`,
    `TTFT ${m.ttft_ms ?? "–"} ms`,
    `latency ${m.latency_ms} ms`,
    `${m.tokens_per_s ?? "–"} tok/s`,
    `${m.completion_tokens} tokens`,
    `${m.requests} request${m.requests > 1 ? "s" : ""}`,
  ];
  const line = el("div", "metrics", parts.join(" · ") + cached);
  line.title = `TTFT is measured from the moment our server got your message (it includes any tool rounds). ` +
    `The final request alone: ${m.ttft_final_request_ms ?? "–"} ms. Latency: to the last token. Tokens per second and the ` +
    `inter-token latency (${m.itl_ms ?? "–"} ms) are for the streamed answer. Finish reason: ${m.finish_reason}.`;
  return line;
}

function renderHistory() {
  $("messages").replaceChildren();
  for (const m of history) {
    if (m.role === "user") bubble("user", m.content);
    else if (m.role === "assistant" && m.content && !m.tool_calls) {
      const pretty = prettyJSON(m.content);
      const { body } = bubble("assistant", pretty || m.content);
      if (pretty) body.classList.add("json");
    }
  }
  $("examples").hidden = history.length > 0;
}

async function send(ev) {
  ev.preventDefault();
  if (busy) return;
  const text = $("input").value.trim();
  if (!text) return;
  const eng = store.engine();
  const settings = chatSettings();
  busy = true;
  lastActivity = Date.now();
  $("send").disabled = true;
  $("input").value = "";
  $("examples").hidden = true;
  history.push({ role: "user", content: text });
  bubble("user", text);
  const { wrap, body } = bubble("assistant", "");
  wrap.classList.add("streaming");
  let current = null;
  try {
    const { metrics, added } = await runTurn(history, settings, {
      delta: (e) => { body.textContent += e.text; wrap.scrollIntoView({ block: "end" }); },
      tool_call: (e) => { current = toolBox(wrap, e.name, e.arguments); body.textContent = ""; },
      tool_result: (e) => { if (current) current.append(el("pre", null, JSON.stringify(e.result, null, 2))); },
    });
    history.push(...added);
    const pretty = settings.json && prettyJSON(body.textContent);
    if (pretty) { body.textContent = pretty; body.classList.add("json"); }
    wrap.append(metricsLine(metrics, eng.gpu));
  } catch (err) {
    history.pop();   // the turn failed: take the visitor's message back out so the history stays valid
    body.textContent = "⚠ " + err.message;
    wrap.classList.add("failed");
    await engineGone();
  } finally {
    wrap.classList.remove("streaming");
    busy = false;
    lastActivity = Date.now();
    $("send").disabled = false;
    store.set("history", history);
  }
}

// ---------------------------------------------------------------- comparison
const median = (xs) => {
  const v = xs.filter((x) => typeof x === "number").sort((a, b) => a - b);
  if (!v.length) return null;
  const mid = Math.floor(v.length / 2);
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
};

function settingsText(row) { return `${row.tools ? "tools on" : "tools off"}, ${row.json ? "JSON" : "text"}, temp ${COMPARE_TEMPERATURE}`; }

async function measure(row) {
  const eng = store.engine();
  const runs = [];
  for (let i = 1; i <= RUNS; i++) {
    $("compare-status").textContent = `${label(eng.engine)}: run ${i} of ${RUNS} for “${row.prompt.slice(0, 40)}”…`;
    lastActivity = Date.now();
    const { metrics, added } = await runTurn([{ role: "user", content: row.prompt }],
      { tools: row.tools, json: row.json, temperature: COMPARE_TEMPERATURE });
    runs.push({ ...metrics, answer: (added[added.length - 1] || {}).content || "",
                tool_calls: added.filter((m) => m.tool_calls).length });
  }
  row.results[eng.engine] = {
    gpu: eng.gpu, runs: runs.length,
    ttft_ms: median(runs.map((r) => r.ttft_ms)), latency_ms: median(runs.map((r) => r.latency_ms)),
    tokens_per_s: median(runs.map((r) => r.tokens_per_s)), completion_tokens: median(runs.map((r) => r.completion_tokens)),
    cached_tokens: runs[runs.length - 1].cached_tokens, prompt_tokens: runs[runs.length - 1].prompt_tokens,
    requests: runs[0].requests, answer: runs[0].answer, all: runs.map((r) => [r.ttft_ms, r.latency_ms, r.tokens_per_s]),
  };
}

async function compareRows(rows) {
  if (busy) return;
  busy = true;
  $("compare-run").disabled = $("compare-missing").disabled = $("send").disabled = $("switch").disabled = true;
  try {
    for (const row of rows) {
      await measure(row);
      saveCompare();
      renderCompare();
    }
    $("compare-status").textContent = "Done.";
  } catch (err) {
    $("compare-status").textContent = "⚠ " + err.message;
    await engineGone();
  } finally {
    busy = false;
    lastActivity = Date.now();
    $("compare-run").disabled = $("compare-missing").disabled = $("send").disabled = $("switch").disabled = false;
  }
}

let compare = [];
function saveCompare() { store.set("compare", compare); }

function addComparePrompt(ev) {
  ev.preventDefault();
  const prompt = $("compare-input").value.trim();
  if (!prompt) return;
  const s = chatSettings();
  let row = compare.find((r) => r.prompt === prompt && r.tools === s.tools && r.json === s.json);
  if (!row) { row = { prompt, tools: s.tools, json: s.json, results: {} }; compare.push(row); }
  compareRows([row]);
}

function cell(row, engine, key, unit, better) {
  const r = row.results[engine];
  const td = el("td", "num");
  if (!r) { td.textContent = "–"; td.classList.add("missing"); return td; }
  const v = r[key];
  td.textContent = v == null ? "–" : `${Math.round(v).toLocaleString()}${unit}`;
  const o = row.results[other(engine)];
  const a = v == null ? null : Math.round(v), b = o && o[key] != null ? Math.round(o[key]) : null;   // compare what is shown
  if (better !== "none" && a != null && b != null && a !== b && (better === "low" ? a < b : a > b)) td.classList.add("better");
  td.title = `${label(engine)} on ${r.gpu}, median of ${r.runs} runs` +
    (key === "ttft_ms" && r.cached_tokens != null ? `; ${r.cached_tokens} of ${r.prompt_tokens} prompt tokens cached` : "") +
    `\nAnswer: ${r.answer.slice(0, 300)}`;
  return td;
}

function renderCompare() {
  const body = $("compare-table").querySelector("tbody");
  body.replaceChildren();
  for (const row of compare) {
    const tr = el("tr");
    tr.append(el("td", "prompt", row.prompt), el("td", "settings", settingsText(row)));
    for (const [key, unit, better] of [["ttft_ms", " ms", "low"], ["latency_ms", " ms", "low"], ["tokens_per_s", " tok/s", "high"], ["completion_tokens", "", "none"]]) {
      tr.append(cell(row, "vllm", key, unit, better), cell(row, "sglang", key, unit, better));
    }
    body.append(tr);
  }
  if (!compare.length) {
    const tr = el("tr");
    const td = el("td", "empty", "No prompts yet. Run one above.");
    td.colSpan = 10;
    tr.append(td);
    body.append(tr);
  }
  const eng = store.engine();
  const missing = eng ? compare.filter((r) => !r.results[eng.engine]) : [];
  $("compare-missing").hidden = !missing.length;
  $("compare-missing").textContent = eng ? `Run the missing rows on ${label(eng.engine)} (${missing.length})` : "";
}

// ---------------------------------------------------------------- the booking database
function showDb() { $("db-text").value = JSON.stringify(db(), null, 2); }
function saveDb() {
  let parsed;
  try { parsed = JSON.parse($("db-text").value); } catch (err) { $("db-status").textContent = "⚠ Not valid JSON: " + err.message; return; }
  if (!parsed || typeof parsed !== "object" || !parsed.bookings || !parsed.flights) {
    $("db-status").textContent = '⚠ It needs a "bookings" and a "flights" object.';
    return;
  }
  store.set("db", parsed);
  $("db-status").textContent = "Saved. The next message uses it.";
}
function resetDb() { store.set("db", null); showDb(); $("db-status").textContent = "Back to the original data."; }

// ---------------------------------------------------------------- boot
async function boot() {
  cfg = await (await fetch("/api/config")).json();
  for (const g of cfg.gpus) { const o = el("option", null, g); o.value = g; o.selected = g === cfg.default_gpu; $("gpu").append(o); }
  for (const [key, e] of Object.entries(cfg.engines)) {
    const lab = el("label", "engine-choice");
    const inp = el("input");
    inp.type = "radio"; inp.name = "engine"; inp.value = key; inp.checked = key === cfg.default_engine;
    lab.append(inp, el("span", "name", e.label), el("span", "note", `version ${e.version}`));
    $("engines").append(lab);
  }
  $("limits").textContent = `${cfg.model_repo} on either engine. Only one engine runs at a time. The GPU stops when you press Stop, ` +
    `after ${fmtTime(cfg.browser_idle_stop_s)} without a message while this page is open, ` +
    `after ${fmtTime(cfg.idle_timeout_s)} of inactivity if you close the page, and always after ${fmtTime(cfg.max_lifetime_s)}.`;
  $("about").textContent = `${cfg.model_repo} · ` + Object.values(cfg.engines).map((e) => `${e.label} ${e.version}`).join(" · ");
  const t = store.token();
  if (t) { $("token-id").value = t.id; $("token-secret").value = t.secret; $("remember").checked = !!localStorage.getItem("ed.token"); }
  history = store.get("history", []);
  compare = store.get("compare", []);
  showDb();
  for (const text of EXAMPLES) {
    const b = el("button", "example", text);
    b.type = "button";
    b.addEventListener("click", () => { $("input").value = text; $("input").focus(); });
    $("examples").append(b);
  }
  $("connect-form").addEventListener("submit", onStartSubmit);
  $("send-form").addEventListener("submit", send);
  $("compare-form").addEventListener("submit", addComparePrompt);
  $("compare-missing").addEventListener("click", () => {
    const eng = store.engine();
    compareRows(compare.filter((r) => !r.results[eng.engine]));
  });
  $("compare-clear").addEventListener("click", () => { compare = []; saveCompare(); renderCompare(); $("compare-status").textContent = ""; });
  $("input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("send-form").requestSubmit(); } });
  $("stop").addEventListener("click", () => stopGpu());
  $("switch").addEventListener("click", switchEngine);
  $("new-chat").addEventListener("click", () => { history = []; store.set("history", null); renderHistory(); });
  $("temperature").addEventListener("input", () => { $("temp-out").textContent = $("temperature").value; });
  $("db-save").addEventListener("click", saveDb);
  $("db-reset").addEventListener("click", resetDb);
  setInterval(watchdog, 5000);

  const eng = store.engine();
  if (eng) {   // page reload: reattach to a running server, or offer Stop if it is still starting
    $("stop").hidden = false;
    const radio = document.querySelector(`input[name="engine"][value="${eng.engine}"]`);
    if (radio) radio.checked = true;
    const st = await postJSON("/api/status", { url: eng.url, api_key: eng.api_key }).catch(() => ({ ready: false }));
    if (st.ready) enterChat();
    else setPill("GPU starting or stopped – press Stop GPU to be sure", "busy");
  }
}
boot();
