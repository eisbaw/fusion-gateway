"""OpenAI-compatible fusion gateway.

Point any OpenAI-compatible client at this server instead of your model server.
Like a router (OpenRouter et al.) it is a drop-in /v1 endpoint -- but where a
router picks ONE backend for a request, this gateway FUSES N generations into
one answer (see core.py). Requests opt in through a QUALIFIED ENDPOINT:

  model alias suffix                      what happens
  ------------------------------------   -------------------------------------
  "<model>"                               passthrough (relayed verbatim,
                                          streaming included)
  "<model>-fusion"                        fuse: N proposers (one n=N request,
                                          prefill-once) + judge synthesis
  "<model>-fusion<K>"  (e.g. -fusion3)    fuse with a K-proposer panel (2..16)
  "<model>-adaptive"                      adaptive: 2 proposers, judge only on
                                          disagreement (see adaptive.py)

Alternatively run with --force-mode fusion|adaptive to make this a DEDICATED
PORT where EVERY request is fused regardless of model name.

Honest scope (see README "When to use it"):
  - Fused requests are non-streaming only. Fusion's first token cannot exist
    until all proposers AND the judge prefill have finished, so streaming would
    be theater; fused requests with "stream": true are rejected with a clear
    error rather than silently degraded. Passthrough requests ARE relayed
    verbatim, streaming included.
  - Chat only (POST /v1/chat/completions, GET /v1/models). Text content only
    for fused requests (multimodal parts are passthrough-only).
  - The judge treats the LAST user message as "the question" when framing its
    synthesis prompt; earlier turns still reach the proposers verbatim.
  - A client temperature <= 0 on a fused request is overridden by the
    configured proposer temperature (greedy branches would be identical); the
    override is reported in the response's "fusion" block as "proposer_temp".

Run:  fusion-gateway --upstream http://localhost:8000 --port 8800
"""

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple

from . import core
from .adaptive import ADAPTIVE_PANEL, adaptive_fuse_messages

log = logging.getLogger("fusion_gateway")

MAX_BODY_BYTES = 32 * 1024 * 1024  # refuse absurd request bodies outright
MAX_PANEL = 16                     # ceiling on client-requested panel size


@dataclass(frozen=True)
class GatewayConfig:
    upstream: str                    # e.g. http://localhost:8000 (no /v1)
    n_proposers: int = 3
    proposer_temp: float = 0.7
    max_tokens: int = 4096
    timeout_s: int = 1200
    api_key: str = "EMPTY"           # upstream key when the client sends none
    force_mode: Optional[str] = None  # None | "fusion" | "adaptive"

    def __post_init__(self):
        if not (2 <= self.n_proposers <= MAX_PANEL):
            raise ValueError(f"n_proposers must be 2..{MAX_PANEL}, "
                             f"got {self.n_proposers}")
        if self.proposer_temp <= 0.0:
            raise ValueError("proposer_temp must be > 0: greedy proposer "
                             "branches would be N identical copies")
        if self.force_mode not in (None, "fusion", "adaptive"):
            raise ValueError(f"force_mode must be fusion|adaptive, "
                             f"got {self.force_mode!r}")


def parse_model_alias(model: str, cfg: GatewayConfig) -> Tuple[str, str, int]:
    """Map a requested model name to (upstream_model, mode, n_proposers).

    mode is one of "passthrough" | "fusion" | "adaptive". The alias suffix is
    always stripped so the upstream never sees it; --force-mode then overrides
    the mode for un-suffixed names (dedicated-port operation). Raises
    ValueError (reported as HTTP 400) on a bad alias.
    """
    base = None
    if model.endswith("-adaptive"):
        base, mode, n = model[: -len("-adaptive")], "adaptive", ADAPTIVE_PANEL
    elif model.endswith("-fusion"):
        base, mode, n = model[: -len("-fusion")], "fusion", cfg.n_proposers
    else:
        head, sep, tail = model.rpartition("-fusion")
        if sep and tail.isascii() and tail.isdigit():
            n = int(tail)
            if not (2 <= n <= MAX_PANEL):
                raise ValueError(f"fusion panel must be 2..{MAX_PANEL}, "
                                 f"got {model!r}")
            base, mode = head, "fusion"
    if base is not None:
        if not base:
            raise ValueError(f"empty upstream model in alias {model!r}")
        return base, mode, n
    if cfg.force_mode == "fusion":
        return model, "fusion", cfg.n_proposers
    if cfg.force_mode == "adaptive":
        return model, "adaptive", ADAPTIVE_PANEL
    return model, "passthrough", 0


def last_user_text(messages: list) -> Optional[str]:
    """The judge frames its synthesis around the most recent user turn."""
    for msg in reversed(messages):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return msg["content"]
    return None


def _completion_response(model: str, result: core.FusionResult, mode: str,
                         n_requested: int, proposer_temp: float) -> dict:
    calls = list(result.proposals) + ([result.judge] if result.judge else [])
    completion_tokens = sum(c.completion_tokens or 0 for c in calls)
    prompt_tokens = sum(c.prompt_tokens or 0 for c in calls)
    n_ok = sum(1 for p in result.proposals if p.ok)
    finish = result.judge.finish_reason if result.judge else \
        next((p.finish_reason for p in result.proposals if p.ok), None)
    return {
        "id": f"fusion-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result.final_text},
            "finish_reason": finish or "stop",
        }],
        # Sums of the upstream's REPORTED usage across every call in the
        # fusion (never re-estimated). The fused prompt is prefilled per call,
        # so prompt_tokens legitimately exceeds a solo call's.
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "fusion": {
            "mode": mode,
            "n_requested": n_requested,
            "n_used": n_ok,
            "proposer_errors": [p.error for p in result.proposals if p.error],
            "proposer_temp": proposer_temp,
            "routed": result.routed,
            "proposer_wall_s": round(result.proposer_wall_s, 3),
            "judge_wall_s": round(result.judge_wall_s, 3),
            "total_wall_s": round(result.total_wall_s, 3),
        },
    }


class GatewayServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying the (frozen) gateway config."""

    def __init__(self, addr, handler, cfg: GatewayConfig):
        self.cfg = cfg
        super().__init__(addr, handler)

    def handle_error(self, request, client_address):
        # Fusion latency is minutes; clients hanging up mid-response is the
        # expected case, not a stack-trace-worthy event.
        import traceback
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError)):
            log.info("client %s disconnected: %s", client_address,
                     type(exc).__name__)
            return
        log.error("unhandled error from %s:\n%s", client_address,
                  traceback.format_exc())


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def cfg(self) -> GatewayConfig:
        return self.server.cfg

    # ------------------------------------------------------------------ util
    def _send_json(self, status: int, payload: dict, close: bool = False) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        # Errors always close the connection: several error paths return
        # before the request body is drained, and leftover bytes on a live
        # keep-alive connection would be parsed as the next request line.
        self._send_json(status, {"error": {"message": message,
                                           "type": "fusion_gateway_error"}},
                        close=True)

    def _client_api_key(self) -> str:
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[len("Bearer "):].strip():
            return auth[len("Bearer "):].strip()
        return self.cfg.api_key

    def log_message(self, fmt, *args):
        log.info("%s - %s", self.address_string(), fmt % args)

    def _read_json_body(self) -> Optional[dict]:
        """Read and parse the request body; on failure send the error and
        return None. Validates framing BEFORE reading so a hostile
        Content-Length cannot hang the thread."""
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            self._error(411, "chunked request bodies are not supported; "
                             "send Content-Length")
            return None
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or not raw_len.strip().isdigit():
            self._error(411, "a valid non-negative Content-Length is required")
            return None
        length = int(raw_len)
        if length > MAX_BODY_BYTES:
            self._error(413, "request body too large")
            return None
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError as e:
            self._error(400, f"invalid JSON body: {e}")
            return None
        if not isinstance(body, dict):
            self._error(400, "request body must be a JSON object")
            return None
        return body

    # ------------------------------------------------------------- upstream
    def _upstream_url(self, path: str) -> str:
        return f"{self.cfg.upstream.rstrip('/')}{path}"

    def _upstream_get(self, path: str) -> dict:
        req = urllib.request.Request(
            self._upstream_url(path),
            headers={"Authorization": f"Bearer {self._client_api_key()}"})
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
            return json.load(resp)

    def _relay_passthrough(self, body: dict) -> None:
        """Forward the request and relay the upstream response bytes verbatim
        (status, Content-Type and body untouched -- streaming included).

        A streamed (or unknown-length) body is relayed close-delimited:
        Connection: close replaces Content-Length, which every HTTP/1.1 client
        (and SSE consumer) handles.
        """
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            self._upstream_url("/v1/chat/completions"), data,
            {"Content-Type": "application/json",
             "Authorization": f"Bearer {self._client_api_key()}"})
        try:
            resp = urllib.request.urlopen(req, timeout=self.cfg.timeout_s)
        except urllib.error.HTTPError as e:
            resp = e  # HTTPError is a response: relay its status + body too
        except Exception as e:  # noqa: BLE001
            return self._error(502, f"upstream request failed: {e}")
        with resp:
            self.send_response(resp.status)
            self.send_header("Content-Type",
                             resp.headers.get("Content-Type",
                                              "application/json"))
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()

    # ------------------------------------------------------------- handlers
    def do_GET(self):  # noqa: N802 (BaseHTTPRequestHandler API)
        try:
            self._do_get()
        except Exception as e:  # noqa: BLE001 -- never drop the connection silently
            log.exception("GET handler failed")
            self._error(500, f"gateway internal error: {type(e).__name__}: {e}")

    def _do_get(self):
        if self.path.rstrip("/") != "/v1/models":
            return self._error(404, f"unknown path {self.path!r}")
        try:
            upstream = self._upstream_get("/v1/models")
        except Exception as e:  # noqa: BLE001
            return self._error(502, f"upstream /v1/models failed: {e}")
        data = list(upstream.get("data", []))
        for entry in list(data):
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                continue
            for suffix in ("-fusion", "-adaptive"):
                alias = dict(entry)
                alias["id"] = f"{entry['id']}{suffix}"
                data.append(alias)
        self._send_json(200, {"object": "list", "data": data})

    def do_POST(self):  # noqa: N802
        try:
            self._do_post()
        except Exception as e:  # noqa: BLE001 -- never drop the connection silently
            log.exception("POST handler failed")
            self._error(500, f"gateway internal error: {type(e).__name__}: {e}")

    def _do_post(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._error(404, f"unknown path {self.path!r}")
        body = self._read_json_body()
        if body is None:
            return

        model = body.get("model")
        messages = body.get("messages")
        if not isinstance(model, str) or not isinstance(messages, list) or not messages:
            return self._error(400, "body must include string 'model' and "
                                    "non-empty list 'messages'")
        if not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                   for m in messages):
            return self._error(400, "each message must be an object with a "
                                    "string 'role'")
        try:
            upstream_model, mode, n = parse_model_alias(model, self.cfg)
        except ValueError as e:
            return self._error(400, str(e))

        if mode == "passthrough":
            body["model"] = upstream_model
            return self._relay_passthrough(body)
        return self._handle_fused(body, model, upstream_model, mode, n,
                                  messages)

    def _handle_fused(self, body: dict, model: str, upstream_model: str,
                      mode: str, n: int, messages: list) -> None:
        if body.get("stream"):
            return self._error(400,
                "fusion is non-streaming by nature: the first token cannot be "
                "produced until every proposer and the judge prefill have "
                "finished (high time-to-first-token). Retry with stream=false; "
                "use fusion for batched/agentic work, not interactive chat.")
        if any(not isinstance(m.get("content"), (str, type(None)))
               for m in messages):
            return self._error(400, "fused requests support text content only "
                                    "(multimodal parts are passthrough-only)")
        prompt = last_user_text(messages)
        if prompt is None:
            return self._error(400, "fused requests need at least one user "
                                    "message with string content")

        temperature = body.get("temperature")
        proposer_temp = temperature if isinstance(temperature, (int, float)) \
            and temperature > 0 else self.cfg.proposer_temp
        max_tokens = body.get("max_tokens")
        if max_tokens is None:
            max_tokens = self.cfg.max_tokens
        elif not isinstance(max_tokens, int) or max_tokens <= 0:
            return self._error(400, "max_tokens must be a positive integer")

        proposer, judge = self._build_roles(upstream_model, proposer_temp,
                                            max_tokens)
        # Proposers receive the client's messages VERBATIM (system prompt and
        # history included); the judge sees committed answers + the last user
        # turn as the question being synthesized. Both fused modes are the
        # library functions -- the gateway adds no orchestration of its own.
        if mode == "adaptive":
            result = adaptive_fuse_messages(messages, prompt, proposer, judge)
        else:
            result = core.fuse_messages(messages, prompt, proposer, n, judge)

        if result.error:
            log.warning("fusion failed (mode=%s model=%s): %s", mode,
                        upstream_model, result.error)
            return self._error(502, f"fusion failed: {result.error}")
        n_ok = sum(1 for p in result.proposals if p.ok)
        log.info("fused mode=%s model=%s routed=%s n=%d/%d walls p=%.1fs j=%.1fs",
                 mode, upstream_model, result.routed, n_ok, n,
                 result.proposer_wall_s, result.judge_wall_s)
        self._send_json(200, _completion_response(model, result, mode, n,
                                                  proposer_temp))

    def _build_roles(self, upstream_model: str, proposer_temp: float,
                     max_tokens: int) -> Tuple[core.Role, core.Role]:
        api_key = self._client_api_key()
        proposer = core.Role(name="proposer", model=upstream_model,
                          base_url=self.cfg.upstream,
                          temperature=proposer_temp, max_tokens=max_tokens,
                          timeout_s=self.cfg.timeout_s, api_key=api_key)
        judge = core.Role(name="judge", model=upstream_model,
                       base_url=self.cfg.upstream, temperature=0.0,
                       max_tokens=max_tokens, timeout_s=self.cfg.timeout_s,
                       api_key=api_key)
        return proposer, judge


def make_server(cfg: GatewayConfig, host: str = "127.0.0.1",
                port: int = 8800) -> GatewayServer:
    """Bind and return the server (not yet serving) -- for embedding/tests."""
    return GatewayServer((host, port), GatewayHandler, cfg)


def serve(cfg: GatewayConfig, host: str = "127.0.0.1", port: int = 8800) -> None:
    """Bind and serve forever (blocking)."""
    server = make_server(cfg, host, port)
    mode = cfg.force_mode or "alias-triggered"
    log.info("fusion-gateway on http://%s:%s -> %s (mode: %s, panel: %d)",
             host, server.server_address[1], cfg.upstream, mode,
             cfg.n_proposers)
    server.serve_forever()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="OpenAI-compatible fusion gateway: N proposers + judge "
                    "synthesis behind a qualified endpoint")
    ap.add_argument("--upstream", required=True,
                    help="OpenAI-compatible backend base URL, e.g. "
                         "http://localhost:8000 or https://openrouter.ai/api")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default loopback; a non-loopback bind "
                         "exposes an UNAUTHENTICATED proxy that spends your "
                         "upstream API credit)")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--n-proposers", type=int, default=3,
                    help=f"panel size for '-fusion' aliases (2..{MAX_PANEL}, "
                         f"default 3)")
    ap.add_argument("--proposer-temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--force-mode", choices=["fusion", "adaptive"],
                    help="dedicated-port operation: fuse EVERY request, "
                         "no model-alias suffix needed")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                    help="upstream API key when the client sends none "
                         "(default: $OPENAI_API_KEY)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        cfg = GatewayConfig(upstream=args.upstream,
                            n_proposers=args.n_proposers,
                            proposer_temp=args.proposer_temp,
                            max_tokens=args.max_tokens, timeout_s=args.timeout,
                            api_key=args.api_key, force_mode=args.force_mode)
    except ValueError as e:
        ap.error(str(e))
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("binding %s: the gateway has NO client authentication and "
                    "forwards requests on your upstream API key", args.host)
    try:
        serve(cfg, host=args.host, port=args.port)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
