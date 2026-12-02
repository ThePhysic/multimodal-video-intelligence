"""Research CLI. Run in the checkout containing configs/ and the work/ artifact store."""

import argparse
import json
from pathlib import Path

from .artifacts import publication_lock, read_rows


def parser():
    p = argparse.ArgumentParser(prog="p3", description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    subs = p.add_subparsers(dest="command", required=True)
    for name in ("search", "export-search"):
        sub = subs.add_parser(name)
        sub.add_argument("query", nargs="?", default="")
        sub.add_argument("--action")
        sub.add_argument("--scene")
        sub.add_argument("--recording-id")
        sub.add_argument("--start-s", type=float)
        sub.add_argument("--end-s", type=float)
        sub.add_argument("--max-confidence", type=float)
        sub.add_argument("--split", choices=("train", "dev", "test"))
        sub.add_argument("--limit", type=int, default=10)
        sub.add_argument("--offset", type=int, default=0)
    for name in ("study", "training-efficiency"):
        subs.add_parser(name).add_argument("--device", default="cuda")
    sub = subs.add_parser("train-manifest")
    sub.add_argument("manifest", type=Path)
    sub.add_argument("--device", default="cpu")
    sub.add_argument("--epochs", type=int, default=5)
    sub.add_argument("--parent-version")
    subs.add_parser("register-run").add_argument("run")
    subs.add_parser("export-parquet").add_argument("manifest", type=Path)
    sub = subs.add_parser("register")
    sub.add_argument("arm", choices=("baseline", "random", "targeted"))
    subs.add_parser("promote").add_argument("version")
    subs.add_parser("rollback")
    for name in ("health", "trace", "stream", "replay"):
        sub = subs.add_parser(name)
        sub.add_argument("--version")
        if name in ("health", "stream", "replay"):
            sub.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
            sub.add_argument(
                "--backend", choices=["torch", "onnx", "tensorrt"], default="torch"
            )
            sub.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
        if name == "stream":
            sub.add_argument("source", type=Path)
            sub.add_argument("log", type=Path)
            sub.add_argument("--window", type=int, default=43)
            sub.add_argument("--hop", type=int, default=1)
            sub.add_argument("--capacity", type=int, default=2)
            sub.add_argument("--deadline-ms", type=float, default=40.0)
            sub.add_argument("--unpaced", action="store_true")
            sub.add_argument("--max-frames", type=int)
        if name == "replay":
            sub.add_argument("split", choices=("train", "dev", "test"))
            sub.add_argument("log", type=Path)
        if name == "trace":
            sub.add_argument("--clip-id", help="resolve an observed clip to its source")
    sub = subs.add_parser("reconcile")
    sub.add_argument("log", type=Path)
    sub.add_argument("--export-failures", action="store_true")
    sub = subs.add_parser("drift")
    sub.add_argument("previous", type=Path)
    sub.add_argument("current", type=Path)
    subs.add_parser("view").add_argument("--port", type=int, default=8765)
    return p


def execute(args):
    root, name = args.root.resolve(), args.command
    if name == "export-parquet":
        from .curation import export_parquet

        return {"table": str(export_parquet(root, args.manifest))}
    if name in ("search", "export-search"):
        from .curation import export_dataset
        from .vision import SearchIndex

        index = SearchIndex(root / "work/vision/index")
        filters = {
            k: getattr(args, k)
            for k in (
                "action",
                "scene",
                "recording_id",
                "start_s",
                "end_s",
                "max_confidence",
                "split",
                "limit",
                "offset",
            )
        }
        hits = index.search(args.query, **filters)
        if name == "search":
            return hits
        lookup = {r["clip_id"]: r for r in read_rows(root / "work/clips.jsonl", expected_sha256=index.meta["manifest_sha256"])}
        selection = {
            "method": "hybrid search",
            "query": args.query,
            "filters": filters,
            "ranked_ids": [r["clip_id"] for r in hits],
            "annotation_version": index.rows[0]["annotation_version"],
        }
        path = export_dataset(root, [lookup[r["clip_id"]] for r in hits], selection)
        return {"manifest": str(path), "sha256": path.stem, "clips": len(hits)}
    if name == "study":
        from .study import run

        return run(root, args.device)["models"]
    if name == "train-manifest":
        from .adapt import adapt

        return adapt(
            root,
            args.manifest,
            device_name=args.device,
            epochs=args.epochs,
            parent_version=args.parent_version,
        )
    if name == "training-efficiency":
        from .efficiency import run

        return run(root, args.device)["medians_including_setup_samples_per_second"]
    if name == "view":
        from .viewer import serve

        return serve(root, args.port)
    if name in ("reconcile", "drift"):
        from .monitor import compare_distributions, reconcile

        if name == "reconcile":
            return reconcile(root, args.log, export_failures=args.export_failures)
        return compare_distributions(read_rows(args.previous), read_rows(args.current))
    from .registry import Registry

    reg = Registry(root / "work/registry")
    if name == "register-run":
        from .adapt import verify_run
        if len(args.run) != 64 or any(c not in "0123456789abcdef" for c in args.run):
            raise ValueError("invalid training run ID")
        path = root / "work/experiments" / args.run
        with publication_lock(path.parent):
            verify_run(path, args.run)
            version = reg.register(
                path / "model.pt",
                path / "study.json",
                path / "manifest.json",
                path / "model.onnx",
                expected_arm="curated",
            )
        return {"version": version}
    if name == "register":
        study = root / "reports/perception/study.json"
        dataset = json.loads(study.read_text())["manifests"][args.arm]
        if len(dataset) != 64 or any(c not in "0123456789abcdef" for c in dataset):
            raise ValueError("invalid training dataset identifier")
        model = root / "work/models" / f"{args.arm}.pt"
        onnx = model.with_suffix(".onnx") if args.arm == "targeted" else None
        return {
            "version": reg.register(
                model, study, root / "work/datasets" / f"{dataset}.json", onnx, expected_arm=args.arm
            )
        }
    if name in ("promote", "rollback"):
        return {"version": reg.promote(getattr(args, "version", None))}
    if name == "trace":
        record = reg.get(args.version)
        for key in ("checkpoint", "manifest", "study", "onnx"):
            if key in record:
                reg.verified(record[key])
        manifest = json.loads(reg.verified(record["manifest"]).read_text())
        result = {
            "deployment": record,
            "dataset": {k: v for k, v in manifest.items() if k != "clips"},
            "example_training_clip": manifest["clips"][0],
        }
        if args.clip_id:
            matches = [
                r
                for r in read_rows(root / "work/clips.jsonl")
                if r["clip_id"] == args.clip_id
            ]
            if len(matches) != 1:
                raise ValueError("unknown observed clip")
            result["observation"] = matches[0]
            identity = ("clip_id", "source_sha256", "frames_sha256")
            result["observation_in_training"] = any(
                all(r[key] == matches[0][key] for key in identity) for r in manifest["clips"]
            )
        return result
    from .sdk import Perception

    sdk = Perception(
        reg,
        version=args.version,
        backend=args.backend,
        device=args.device,
        precision=args.precision,
    )
    if name == "health":
        sdk.warmup()
        return {
            "ready": True,
            "backend": sdk.backend,
            "device": str(sdk.device),
            "model_version": sdk.record["version"],
        }
    if name == "stream":
        from .stream import replay

        return replay(
            sdk,
            args.source,
            args.log,
            window=args.window,
            hop=args.hop,
            capacity=args.capacity,
            deadline_ms=args.deadline_ms,
            paced=not args.unpaced,
            max_frames=args.max_frames,
        )
    if name == "replay":
        from .monitor import replay_split

        replay_split(sdk, root, args.split, args.log)
        return sdk.stats()


def main():
    args = parser().parse_args()
    result = execute(args)
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
