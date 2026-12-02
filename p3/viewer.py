"""Loopback-only research viewer with source-referenced clip playback."""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import av

from .artifacts import read_rows, scoped
from .curation import export_dataset
from .vision import SearchIndex


def clip_mp4(root, row):
    buffer = io.BytesIO()
    with (
        av.open(str(scoped(root, row["source_path"]))) as source,
        av.open(buffer, "w", format="mp4") as out,
    ):
        video = source.streams.video[0]
        stream = out.add_stream("libx264", rate=video.average_rate)
        stream.width, stream.height = video.width, video.height
        stream.pix_fmt = "yuv420p"
        for frame in source.decode(video):
            pts = float(frame.pts * frame.time_base)
            if pts < row["start_s"]:
                continue
            if pts >= row["end_s"]:
                break
            frame.pts = None
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return buffer.getvalue()


def serve(root, port):
    rows = {r["clip_id"]: r for r in read_rows(root / "work/clips.jsonl")}
    index = SearchIndex(root / "work/vision/index")
    predictions = {
        r["clip_id"]: r
        for r in json.loads(
            (root / "reports/perception/test_predictions.json").read_text()
        )
    }
    development = root / "reports/deployment/development_predictions.json"
    if development.exists():
        predictions.update(
            {r["clip_id"]: r for r in json.loads(development.read_text())}
        )
    report = json.loads((root / "reports/perception/study.json").read_text())
    lock = threading.Lock()
    html = Path(__file__).with_name("viewer.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def data(self, value, status=200):
            self.reply(
                json.dumps(value, allow_nan=False).encode(), "application/json", status
            )

        def do_GET(self):
            url = urlsplit(self.path)
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self.reply(html, "text/html; charset=utf-8")
                elif url.path == "/api/config":
                    self.data(
                        {
                            "queries": index.meta["query_text"],
                            "taxonomy": {
                                key: list(values)
                                for key, values in index.meta["taxonomy"].items()
                            },
                            "failure": report["failure"],
                            "models": report["models"],
                            "clips": len(rows),
                        }
                    )
                elif url.path == "/api/search":
                    with lock:
                        results = index.search(
                            params.get("q", ""),
                            action=params.get("action"),
                            scene=params.get("scene"),
                            split=params.get("split"),
                            limit=len(rows),
                        )
                    if params.get("failures") == "1":
                        failures = set(report["failure"]["development_queries"])
                        results = [r for r in results if r["clip_id"] in failures]
                    self.data(
                        [
                            {
                                **r,
                                "frame_range": rows[r["clip_id"]]["frame_range"],
                                "perception": predictions.get(r["clip_id"]),
                            }
                            for r in results[:48]
                        ]
                    )
                elif url.path == "/clip.mp4":
                    self.reply(clip_mp4(root, rows[params["id"]]), "video/mp4")
                else:
                    self.data({"error": "unknown route"}, 404)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                self.data({"error": str(exc)}, 400)

        def do_POST(self):
            if self.path != "/api/export":
                return self.data({"error": "unknown route"}, 404)
            # Browser writes require a same-origin JSON request to this loopback service.
            host = self.headers.get("Host", "")
            if (
                host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or self.headers.get("Origin", f"http://{host}") != f"http://{host}"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.data({"error": "same-origin JSON required"}, 403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32000:
                    raise ValueError("invalid request size")
                req = json.loads(self.rfile.read(size))
                requested = req["ids"]
                if not isinstance(requested, list) or not 0 < len(requested) <= 48:
                    raise ValueError("select up to 48 clips")
                chosen = [rows[i] for i in requested]
                manifest = export_dataset(
                    root,
                    chosen,
                    {
                        "method": "reviewed search results",
                        "search": req["search"],
                        "annotation_version": index.rows[0]["annotation_version"],
                    },
                )
                self.data(
                    {
                        "manifest": manifest.relative_to(root).as_posix(),
                        "clips": len(chosen),
                    }
                )
            except (ValueError, KeyError, TypeError) as exc:
                self.data({"error": str(exc)}, 400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
