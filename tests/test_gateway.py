"""End-to-end gateway tests: real HTTP through the gateway to a stub upstream.

A stub OpenAI-compatible upstream runs in-process; the gateway runs in-process
on an ephemeral port; the client is plain urllib / http.client. No GPU, no
network beyond localhost, no third-party packages. Includes hostile-framing
cases (negative Content-Length, chunked bodies, malformed JSON shapes) and an
upstream that ignores `n` -- the failure modes a cooperative stub would hide.
"""

import http.client
import json
import logging
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fusion_gateway.gateway import (GatewayConfig, make_server,
                                    parse_model_alias)

logging.getLogger("fusion_gateway").addHandler(logging.NullHandler())
logging.getLogger("fusion_gateway").propagate = False


class StubUpstream(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible upstream. Records every request body.

    Knobs (attributes on the server object):
      branch_texts : texts returned for an n>=2 request
      solo_text    : text returned for a single-choice request
      honor_n      : if False, always return ONE choice (backends ignoring n)
      fail_status  : if set, every chat request returns this HTTP status
      stream_body  : raw body returned (as text/event-stream) when stream=true
    """
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._reply(200, json.dumps(
                {"object": "list",
                 "data": [{"id": "stub-model", "object": "model"},
                          {"object": "model"}]}))  # entry without id: skipped
        else:
            self._reply(404, "{}")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length))
        self.server.requests.append(req)
        if self.server.fail_status:
            self._reply(self.server.fail_status,
                        json.dumps({"error": {"message": "stub upstream boom"}}))
            return
        if req.get("stream"):
            self._reply(200, self.server.stream_body,
                        content_type="text/event-stream")
            return
        n = req.get("n", 1)
        if n >= 2 and self.server.honor_n:
            texts = list(self.server.branch_texts[:n])
            while len(texts) < n:
                texts.append("pad. The answer is (A)")
            choices = [{"index": i,
                        "message": {"role": "assistant", "content": t},
                        "finish_reason": "stop"} for i, t in enumerate(texts)]
            usage = {"prompt_tokens": 50, "completion_tokens": 10 * n}
        else:
            choices = [{"index": 0,
                        "message": {"role": "assistant",
                                    "content": self.server.solo_text},
                        "finish_reason": "stop"}]
            usage = {"prompt_tokens": 50, "completion_tokens": 10}
        self._reply(200, json.dumps({"id": "stub", "object": "chat.completion",
                                     "model": req.get("model"),
                                     "choices": choices, "usage": usage}))

    def _reply(self, status, body, content_type="application/json"):
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def start_stub():
    stub = ThreadingHTTPServer(("127.0.0.1", 0), StubUpstream)
    stub.requests = []
    stub.branch_texts = []
    stub.solo_text = "solo reply"
    stub.honor_n = True
    stub.fail_status = None
    stub.stream_body = "data: hello\n\ndata: [DONE]\n\n"
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    return stub


def start_gateway(cfg):
    server = make_server(cfg, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class GatewayE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = start_stub()
        cfg = GatewayConfig(
            upstream=f"http://127.0.0.1:{cls.upstream.server_address[1]}",
            n_proposers=3, timeout_s=30)
        cls.gateway, cls.base = start_gateway(cfg)

    @classmethod
    def tearDownClass(cls):
        cls.gateway.shutdown()
        cls.upstream.shutdown()

    def setUp(self):
        self.upstream.requests.clear()
        self.upstream.branch_texts = ["b1. The answer is (A)",
                                      "b2. The answer is (B)",
                                      "b3. The answer is (A)"]
        self.upstream.solo_text = "solo reply"
        self.upstream.honor_n = True
        self.upstream.fail_status = None

    def chat(self, model, prompt="What is 2+2?", **extra):
        payload = {"model": model,
                   "messages": [{"role": "user", "content": prompt}], **extra}
        return post(f"{self.base}/v1/chat/completions", payload)

    # ------------------------------------------------------------ passthrough
    def test_passthrough_relays_verbatim(self):
        status, body = self.chat("stub-model")
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "solo reply")
        self.assertEqual(len(self.upstream.requests), 1)
        self.assertNotIn("n", self.upstream.requests[0])

    def test_passthrough_streaming_relayed_raw(self):
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            json.dumps({"model": "stub-model", "stream": True,
                        "messages": [{"role": "user", "content": "hi"}]}).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type"))
            self.assertIn("data: hello", resp.read().decode())

    def test_passthrough_upstream_error_status_relayed(self):
        self.upstream.fail_status = 500
        status, body = self.chat("stub-model")
        self.assertEqual(status, 500)
        self.assertIn("stub upstream boom", json.dumps(body))

    # ----------------------------------------------------------------- fusion
    def test_fusion_alias_prefill_once_dispatch_plus_judge(self):
        self.upstream.solo_text = "SYNTHESIS. The answer is (A)"
        status, body = self.chat("stub-model-fusion")
        self.assertEqual(status, 200)
        # exactly TWO upstream calls: one n=3 proposer request + one judge
        self.assertEqual(len(self.upstream.requests), 2)
        proposer_req, judge_req = self.upstream.requests
        self.assertEqual(proposer_req["n"], 3)
        self.assertEqual(proposer_req["model"], "stub-model")  # alias stripped
        self.assertNotIn("n", judge_req)
        self.assertEqual(judge_req["temperature"], 0.0)
        judge_prompt = judge_req["messages"][-1]["content"]
        for b in ("b1", "b2", "b3"):
            self.assertIn(b, judge_prompt)
        self.assertEqual(body["choices"][0]["message"]["content"],
                         "SYNTHESIS. The answer is (A)")
        self.assertEqual(body["fusion"]["mode"], "fusion")
        self.assertEqual(body["fusion"]["n_requested"], 3)
        self.assertEqual(body["fusion"]["n_used"], 3)

    def test_fusion_k_alias_sets_panel_size(self):
        status, body = self.chat("stub-model-fusion2")
        self.assertEqual(status, 200)
        self.assertEqual(self.upstream.requests[0]["n"], 2)
        self.assertEqual(body["fusion"]["n_requested"], 2)

    def test_fusion_oversized_panel_rejected(self):
        status, body = self.chat("stub-model-fusion9999")
        self.assertEqual(status, 400)
        self.assertIn("2..16", body["error"]["message"])
        self.assertEqual(self.upstream.requests, [])

    def test_bare_suffix_alias_rejected(self):
        status, body = self.chat("-fusion")
        self.assertEqual(status, 400)
        self.assertIn("empty upstream model", body["error"]["message"])

    def test_upstream_ignoring_n_fails_loud_not_silently_degraded(self):
        self.upstream.honor_n = False
        status, body = self.chat("stub-model-fusion")
        self.assertEqual(status, 502)
        self.assertIn("does not support n>1", body["error"]["message"])

    def test_usage_reports_all_three_openai_fields(self):
        status, body = self.chat("stub-model-fusion")
        self.assertEqual(status, 200)
        usage = body["usage"]
        # proposer call (aggregate) + judge call, straight from stub's numbers
        self.assertEqual(usage["prompt_tokens"], 50 + 50)
        self.assertEqual(usage["completion_tokens"], 30 + 10)
        self.assertEqual(usage["total_tokens"],
                         usage["prompt_tokens"] + usage["completion_tokens"])
        self.assertIsNotNone(body["choices"][0]["finish_reason"])

    def test_client_greedy_temperature_is_overridden_and_reported(self):
        status, body = self.chat("stub-model-fusion", temperature=0)
        self.assertEqual(status, 200)
        self.assertEqual(self.upstream.requests[0]["temperature"], 0.7)
        self.assertEqual(body["fusion"]["proposer_temp"], 0.7)

    def test_zero_max_tokens_rejected_not_silently_defaulted(self):
        status, body = self.chat("stub-model-fusion", max_tokens=0)
        self.assertEqual(status, 400)
        self.assertIn("max_tokens", body["error"]["message"])

    def test_streaming_fused_rejected_with_clear_error(self):
        status, body = self.chat("stub-model-fusion", stream=True)
        self.assertEqual(status, 400)
        self.assertIn("non-streaming", body["error"]["message"])
        self.assertEqual(self.upstream.requests, [])

    def test_system_prompt_and_history_reach_proposers_verbatim(self):
        msgs = [{"role": "system", "content": "be terse"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "one"},
                {"role": "user", "content": "second?"}]
        status, _ = post(f"{self.base}/v1/chat/completions",
                         {"model": "stub-model-fusion", "messages": msgs})
        self.assertEqual(status, 200)
        self.assertEqual(self.upstream.requests[0]["messages"], msgs)
        # judge frames the LAST user turn as the question
        judge_prompt = self.upstream.requests[1]["messages"][-1]["content"]
        self.assertIn("second?", judge_prompt)

    # --------------------------------------------------------------- adaptive
    def test_adaptive_agreement_skips_judge(self):
        self.upstream.branch_texts = ["p1. The answer is (C)",
                                      "p2. The answer is (C)"]
        status, body = self.chat("stub-model-adaptive")
        self.assertEqual(status, 200)
        self.assertEqual(len(self.upstream.requests), 1)  # NO judge call
        self.assertEqual(body["fusion"]["routed"], "agree")
        self.assertEqual(body["choices"][0]["message"]["content"],
                         "p1. The answer is (C)")

    def test_adaptive_disagreement_runs_judge(self):
        self.upstream.branch_texts = ["p1. The answer is (C)",
                                      "p2. The answer is (D)"]
        self.upstream.solo_text = "JUDGED. The answer is (C)"
        status, body = self.chat("stub-model-adaptive")
        self.assertEqual(status, 200)
        self.assertEqual(len(self.upstream.requests), 2)
        self.assertEqual(body["fusion"]["routed"], "judge")
        self.assertTrue(body["choices"][0]["message"]["content"].startswith("JUDGED"))

    # ------------------------------------------------------- malformed input
    def test_missing_messages_rejected(self):
        status, _ = post(f"{self.base}/v1/chat/completions",
                         {"model": "stub-model-fusion"})
        self.assertEqual(status, 400)

    def test_non_dict_message_entries_rejected_not_crash(self):
        status, body = post(f"{self.base}/v1/chat/completions",
                            {"model": "stub-model-fusion",
                             "messages": ["just a string"]})
        self.assertEqual(status, 400)
        self.assertIn("string 'role'", body["error"]["message"])

    def test_non_object_json_body_rejected_not_crash(self):
        req = urllib.request.Request(f"{self.base}/v1/chat/completions",
                                     json.dumps([1, 2, 3]).encode(),
                                     {"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=10)
            self.fail("expected HTTPError")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)
            self.assertIn("JSON object", json.load(e)["error"]["message"])

    def test_negative_content_length_rejected_immediately(self):
        conn = http.client.HTTPConnection("127.0.0.1",
                                          self.gateway.server_address[1],
                                          timeout=5)
        conn.putrequest("POST", "/v1/chat/completions", skip_host=False)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "-1")
        conn.endheaders()
        resp = conn.getresponse()  # must answer, not hang until timeout
        self.assertEqual(resp.status, 411)
        conn.close()

    def test_chunked_body_rejected_with_411(self):
        conn = http.client.HTTPConnection("127.0.0.1",
                                          self.gateway.server_address[1],
                                          timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(b"0\r\n\r\n")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 411)
        conn.close()

    def test_error_with_unread_body_closes_connection_no_desync(self):
        # A 404 whose request body was never drained MUST NOT leave the
        # leftover bytes to be parsed as the next request line.
        conn = http.client.HTTPConnection("127.0.0.1",
                                          self.gateway.server_address[1],
                                          timeout=5)
        payload = json.dumps({"model": "m", "messages": []}).encode()
        conn.request("POST", "/bogus", body=payload,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 404)
        self.assertEqual(resp.headers.get("Connection"), "close")
        resp.read()
        conn.close()

    # ----------------------------------------------------------------- models
    def test_models_endpoint_lists_aliases_and_skips_idless_entries(self):
        with urllib.request.urlopen(f"{self.base}/v1/models", timeout=10) as resp:
            body = json.load(resp)
        ids = {m["id"] for m in body["data"] if "id" in m}
        self.assertEqual(ids, {"stub-model", "stub-model-fusion",
                               "stub-model-adaptive"})


class ForceModeE2E(unittest.TestCase):
    """--force-mode adaptive: every request fused, no alias needed."""

    @classmethod
    def setUpClass(cls):
        cls.upstream = start_stub()
        cfg = GatewayConfig(
            upstream=f"http://127.0.0.1:{cls.upstream.server_address[1]}",
            timeout_s=30, force_mode="adaptive")
        cls.gateway, cls.base = start_gateway(cfg)

    @classmethod
    def tearDownClass(cls):
        cls.gateway.shutdown()
        cls.upstream.shutdown()

    def test_plain_model_name_is_fused(self):
        self.upstream.branch_texts = ["x. The answer is (A)",
                                      "y. The answer is (A)"]
        status, body = post(f"{self.base}/v1/chat/completions",
                            {"model": "stub-model",
                             "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(status, 200)
        self.assertEqual(body["fusion"]["mode"], "adaptive")
        self.assertEqual(body["fusion"]["routed"], "agree")
        self.assertEqual(self.upstream.requests[0]["n"], 2)
        self.assertEqual(self.upstream.requests[0]["model"], "stub-model")


class TestGatewayConfig(unittest.TestCase):
    def test_greedy_proposer_temp_rejected_at_config_time(self):
        with self.assertRaises(ValueError):
            GatewayConfig(upstream="http://x", proposer_temp=0.0)

    def test_panel_bounds_enforced(self):
        with self.assertRaises(ValueError):
            GatewayConfig(upstream="http://x", n_proposers=1)
        with self.assertRaises(ValueError):
            GatewayConfig(upstream="http://x", n_proposers=17)

    def test_config_is_frozen(self):
        import dataclasses
        cfg = GatewayConfig(upstream="http://x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.n_proposers = 5


class TestAliasParsing(unittest.TestCase):
    def setUp(self):
        self.cfg = GatewayConfig(upstream="http://x", n_proposers=3)

    def test_plain_model_passthrough(self):
        self.assertEqual(parse_model_alias("m", self.cfg), ("m", "passthrough", 0))

    def test_fusion_suffix_uses_configured_panel(self):
        self.assertEqual(parse_model_alias("m-fusion", self.cfg), ("m", "fusion", 3))

    def test_fusion_k_suffix(self):
        self.assertEqual(parse_model_alias("m-fusion5", self.cfg), ("m", "fusion", 5))

    def test_fusion1_rejected(self):
        with self.assertRaises(ValueError):
            parse_model_alias("m-fusion1", self.cfg)

    def test_non_ascii_digits_not_treated_as_panel_size(self):
        # Arabic-Indic '3': not an alias, falls through to passthrough
        model = "m-fusion٣"
        self.assertEqual(parse_model_alias(model, self.cfg),
                         (model, "passthrough", 0))

    def test_adaptive_suffix(self):
        self.assertEqual(parse_model_alias("m-adaptive", self.cfg),
                         ("m", "adaptive", 2))

    def test_force_mode_fuses_unsuffixed_models(self):
        cfg = GatewayConfig(upstream="http://x", n_proposers=4, force_mode="fusion")
        self.assertEqual(parse_model_alias("m", cfg), ("m", "fusion", 4))


if __name__ == "__main__":
    unittest.main()
