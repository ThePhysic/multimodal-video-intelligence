"""Loopback-only research viewer with source-referenced clip playback."""

import hashlib
import io
import json
import threading
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import av

from .artifacts import read_rows, scoped
from .curation import export_dataset
from .vision import SearchIndex


def clip_mp4(root, row):
    buffer = io.BytesIO()
    with scoped(root, row["source_path"]).open("rb") as media:
        if hashlib.file_digest(media, "sha256").hexdigest() != row["source_sha256"]:
            raise ValueError("preview recording has changed")
        media.seek(0)
        _encode_preview(media, buffer, row)
    return buffer.getvalue()


def _encode_preview(media, buffer, row):
    start, end = (Fraction(str(row[k])) for k in ("start_s", "end_s"))
    with av.open(media) as source, av.open(buffer, "w", format="mp4") as out:
        video = source.streams.video[0]
        stream = out.add_stream("libx264", rate=video.average_rate or 25)
        stream.width, stream.height = video.width, video.height
        stream.pix_fmt = (
            "yuv420p" if video.width % 2 == video.height % 2 == 0 else "yuv444p"
        )
        stream.codec_context.time_base = video.time_base
        stream.codec_context.max_b_frames = 0
        origin = previous = pending = None

        def mux(packets):
            nonlocal pending
            for packet in packets:
                if pending is not None:
                    pending.duration = packet.pts - pending.pts
                    out.mux(pending)
                pending = packet

        for frame in source.decode(video):
            if frame.pts is None:
                raise ValueError("preview frame has no presentation timestamp")
            pts = frame.pts * frame.time_base
            if pts < start:
                continue
            if pts >= end:
                break
            if previous is not None and pts <= previous:
                raise ValueError("non-increasing preview timestamps")
            if origin is None:
                origin = pts
            previous = pts
            frame.pts = round((pts - origin) / frame.time_base)
            mux(stream.encode(frame))
        mux(stream.encode())
        if pending is None:
            raise ValueError("no frames in preview interval")
        pending.duration = max(1, round((end - previous) / pending.time_base))
        out.mux(pending)


def make_server(root, port):
    index = SearchIndex(root / "work/vision/index")
    catalog = index.meta["manifest_sha256"]
    rows = {
        r["clip_id"]: r
        for r in read_rows(root / "work/clips.jsonl", expected_sha256=catalog)
    }
    study_bytes = (root / "reports/perception/study.json").read_bytes()
    report = json.loads(study_bytes)
    if report["source_manifest_sha256"] != catalog:
        raise ValueError("perception study and index refer to different catalogs")

    def overlays(path, expected):
        data = path.read_bytes()
        if expected and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"prediction overlay checksum mismatch: {path.name}")
        return {r["clip_id"]: r for r in json.loads(data)}

    predictions = overlays(
        root / "reports/perception/test_predictions.json",
        report.get("test_predictions_sha256"),
    )
    development = root / "reports/deployment/development_predictions.json"
    lifecycle = development.with_name("lifecycle.json")
    if development.exists() and lifecycle.exists():
        deployed = json.loads(lifecycle.read_bytes())
        if deployed["active"]["study"] == hashlib.sha256(study_bytes).hexdigest():
            predictions.update(
                overlays(development, deployed.get("development_predictions_sha256"))
            )
    lock = threading.Lock()
    html = Path(__file__).with_name("viewer.html").read_bytes()

    def find_results(params):
        if (
            not isinstance(params, dict)
            or set(params) - {"q", "action", "scene", "split", "failures"}
            or any(not isinstance(v, str) for v in params.values())
            or params.get("failures") not in (None, "1")
        ):
            raise ValueError("invalid search parameters")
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
        return results[:48]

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
                    self.data(
                        [
                            {
                                **r,
                                "frame_range": rows[r["clip_id"]]["frame_range"],
                                "perception": predictions.get(r["clip_id"]),
                            }
                            for r in find_results(params)
                        ]
                    )
                elif url.path == "/clip.mp4":
                    self.reply(clip_mp4(root, rows[params["id"]]), "video/mp4")
                else:
                    self.data({"error": "unknown route"}, 404)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                self.data({"error": str(exc)}, 400)
            except (ImportError, OSError, RuntimeError) as exc:
                self.data({"error": str(exc)}, 503)

        def do_POST(self):
            if self.path != "/api/export":
                return self.data({"error": "unknown route"}, 404)
            # Browser writes require a same-origin JSON request to this loopback service.
            host = self.headers.get("Host", "")
            port = self.server.server_port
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
                hits = {r["clip_id"] for r in find_results(req["search"])}
                if len(set(requested)) != len(requested) or not set(requested) <= hits:
                    raise ValueError(
                        "selection must contain distinct clips returned by this search"
                    )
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
            except (ImportError, OSError, RuntimeError) as exc:
                self.data({"error": str(exc)}, 503)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(root, port):
    with make_server(root, port) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
