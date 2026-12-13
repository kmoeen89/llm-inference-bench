"""A tiny OpenAI-compatible streaming server with fixed, known timings.

It exists to test the benchmark itself: if the harness reports a TTFT far from the
configured delay, the harness is wrong, not the model. Standard library only.

    llm-bench mock-server --port 8901
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MockSettings:
    ttft_s = 0.05
    per_token_s = 0.004
    max_output_tokens = 64


def _chunk(model: str, delta: dict, finish: str | None = None) -> bytes:
    body = {
        "id": "mock",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep benchmark output clean
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        model = request.get("model", "mock")
        n_tokens = min(int(request.get("max_tokens") or MockSettings.max_output_tokens), MockSettings.max_output_tokens)
        prompt_tokens = sum(len(m.get("content", "").split()) for m in request.get("messages", []))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        time.sleep(MockSettings.ttft_s)
        for i in range(n_tokens):
            if i:
                time.sleep(MockSettings.per_token_s)
            self.wfile.write(_chunk(model, {"content": f"tok{i} "}))
            self.wfile.flush()
        self.wfile.write(_chunk(model, {}, finish="length"))
        if (request.get("stream_options") or {}).get("include_usage"):
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": n_tokens, "total_tokens": prompt_tokens + n_tokens}
            body = {"id": "mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": model, "choices": [], "usage": usage}
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def start_mock_server(port: int = 8901) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
