"""Fake vLLM completions server for the CPU preflight / local test (stdlib only). Records every request; answers with a plausible forced answer."""
import json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
RECEIVED = []
DELAY = [0.0]
ANS = "CLAIM\noutput: y1\ncomponents: L1.6, L2.4\nfunction: f0 AND NOT f7\nablation_effect: 0.8<|end_message|>"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode(); self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/v1/models"): self._send(200, json.dumps({"data": [{"id": "thinkingmachines/Inkling-2-Mini"}]}))
        elif self.path.startswith("/metrics"):
            n = len(RECEIVED); self._send(200, f"# HELP x\nvllm:prompt_tokens_total{{engine=\"0\"}} {n * 1000}.0\nvllm:generation_tokens_total{{engine=\"0\"}} {n * 40}.0\nvllm:num_requests_running{{engine=\"0\"}} 3.0\nvllm:prefix_cache_hits_total{{engine=\"0\"}} {n * 500}.0\n", "text/plain")
        else: self._send(404, "{}")
    def do_POST(self):
        o = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        import time; time.sleep(DELAY[0])
        RECEIVED.append({"n_prompt": len(o["prompt"]), "tail": o["prompt"][-3:], "max_tokens": o["max_tokens"], "temperature": o["temperature"], "seed": o["seed"], "skip_special_tokens": o.get("skip_special_tokens")})
        self._send(200, json.dumps({"choices": [{"text": ANS, "finish_reason": "stop"}], "usage": {"prompt_tokens": len(o["prompt"]), "completion_tokens": 40}}))
def start(port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv
