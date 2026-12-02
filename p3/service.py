"""Loopback inference endpoint for one pinned model per request."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .perception import SAMPLE_SHAPE
from .registry import Registry
from .sdk import Perception


class InferenceServer(ThreadingHTTPServer):
    request_queue_size = 8

    def __init__(
        self, address, registry, backend, device, precision, max_connections=4
    ):
        self.registry = registry
        self.backend, self.device, self.precision = backend, device, precision
        self.slots = threading.BoundedSemaphore(max_connections)
        self.lock = threading.Lock()
        self.sdk = None
        self.failures = 0
        super().__init__(address, Handler)

    def client(self):
        version = self.registry.get()["version"]
        if self.sdk is None or version != self.sdk.record["version"]:
            candidate = Perception(
                self.registry,
                version=version,
                backend=self.backend,
                device=self.device,
                precision=self.precision,
            )
            candidate.warmup()
            self.sdk = candidate
        return self.sdk

    def process_request(self, request, client_address):
        request.settimeout(5)
        if not self.slots.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
                )
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        body = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            # A health probe or client can time out while a new model warms up.
            self.close_connection = True

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"live": True})
        if self.path != "/ready":
            return self.reply(404, {"error": "unknown route"})
        try:
            with self.server.lock:
                sdk = self.server.client()
                data = {
                    **sdk.stats(),
                    "ready": True,
                    "backend": sdk.backend,
                    "errors": self.server.failures,
                }
            return self.reply(200, data)
        except (ImportError, LookupError, OSError, RuntimeError, ValueError) as exc:
            return self.reply(503, {"ready": False, "error": str(exc)})

    def do_POST(self):
        if urlsplit(self.path).path != "/predict":
            return self.reply(404, {"error": "unknown route"})
        size = int(np.prod(SAMPLE_SHAPE))
        if (
            self.headers.get_content_type() != "application/octet-stream"
            or self.headers.get("Content-Length") != str(size)
        ):
            return self.reply(
                400, {"error": f"send exactly {size} bytes of RGB uint8 clip data"}
            )
        data = self.rfile.read(size)
        if len(data) != size:
            return self.reply(400, {"error": "incomplete clip"})
        pixels = np.frombuffer(data, np.uint8).reshape(SAMPLE_SHAPE).copy()
        try:
            with self.server.lock:
                result = self.server.client().predict(pixels)
            return self.reply(200, result)
        except (ImportError, LookupError, OSError, RuntimeError, ValueError) as exc:
            with self.server.lock:
                self.server.failures += 1
            return self.reply(503, {"error": str(exc)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--backend", choices=["torch", "onnx", "tensorrt"], default="torch"
    )
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    args = parser.parse_args()
    with InferenceServer(
        (args.host, args.port),
        Registry(Path("work/registry")),
        args.backend,
        args.device,
        args.precision,
    ) as server:
        server.serve_forever()
