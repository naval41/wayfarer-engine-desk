"""Everything you might want to change in one place."""
import os

# --- the model: the Session 4 lab model, which runs on both engines on a T4
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SERVED_NAME = "qwen2.5"
MAX_MODEL_LEN = 4096
ENGINE_PORT = 8000

# --- the two engines. Same model, same context length, same port behind the same gate; each with the
# tool-call parser for Qwen2.5 and cached-token reporting switched on, so both report the same fields.
ENGINES = {
    "vllm": {"label": "vLLM", "version": "0.33.0"},      # the Session 3 pin
    "sglang": {"label": "SGLang", "version": "0.5.23"},  # the Session 4 pin
}
DEFAULT_ENGINE = "vllm"

# --- GPUs a visitor may pick (Modal names)
GPUS = ["T4", "L4", "A10G"]
DEFAULT_GPU = "T4"

# --- money safety: every sandbox gets a hard lifetime and an idle timeout from Modal itself,
# so a GPU stops even if this website, the browser tab and the network all disappear.
MAX_LIFETIME_S = int(os.environ.get("TD_MAX_LIFETIME_S", 60 * 60))   # hard cap: 1 hour
IDLE_TIMEOUT_S = int(os.environ.get("TD_IDLE_TIMEOUT_S", 15 * 60))   # Modal-side idle stop
BROWSER_IDLE_STOP_S = int(os.environ.get("TD_BROWSER_IDLE_STOP_S", 10 * 60))  # page stops the GPU after this
READY_TIMEOUT_S = 14 * 60   # first start builds the image; stays under the host's 15-min HTTP request limit (Railway)

MODAL_APP_NAME = "wayfarer-engine-desk"   # created in the VISITOR's Modal account

# --- web server
BIND_HOST = os.environ.get("TD_BIND_HOST", "127.0.0.1")   # Railway sets 0.0.0.0; the default stays loopback
BIND_PORT = int(os.environ.get("PORT", os.environ.get("TD_BIND_PORT", "8765")))
TRUST_PROXY = os.environ.get("TD_TRUST_PROXY", "").lower() == "true"   # read X-Forwarded-For (Railway)
MAX_BODY_BYTES = 256 * 1024
