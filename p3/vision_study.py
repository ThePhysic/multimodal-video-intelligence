"""Run the actor-isolated annotation, adapter, distillation and retrieval study."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import tempfile
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F
import transformers

from .vision import rank
from .curation import check_splits
from .vision_release import publish_generation
from .vision_models import Encoder, checked_clips, train_adapter
from .artifacts import (
    atomic_bytes,
    canonical as json_bytes,
    digest,
    file_digest as sha,
    scoped,
    write_json as write_report,
)


def load_rows(manifest, data_root):
    content = manifest.read_bytes()
    rows = [json.loads(x) for x in content.splitlines() if x.strip()]
    check_splits(rows)
    if {r["split"] for r in rows} != {"train", "dev", "test"}:
        raise ValueError("expected train, dev, and test")
    for row in rows:
        path = scoped(data_root, row["frames_path"])
        actual = sha(path)
        if row.get("frames_sha256", actual) != actual:
            raise ValueError(f"input frame digest differs for {row['clip_id']}")
        row.update(frames_path=path, frames_sha256=actual)
    check_splits(rows)
    return rows, hashlib.sha256(content).hexdigest()


def features(encoder, cfg, role, root, rows, frame_hashes, batch):
    runtime = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(encoder.device),
        "gpu": torch.cuda.get_device_name(encoder.device)
        if encoder.device.type == "cuda"
        else None,
        "cuda": torch.version.cuda,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    config_key = digest(
        {"encoder": cfg[role], "files": encoder.bundle_digest, "runtime": runtime}
    )
    directory = root / "features" / cfg[role]["revision"] / "bicubic-v2" / config_key
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{h}.npz" for h in frame_hashes]
    stored = [None] * len(rows)
    missing = []

    def valid(array):
        return (
            array.shape == (8, encoder.model.config.projection_dim)
            and array.dtype == np.float32
            and np.isfinite(array).all()
            and np.allclose(np.linalg.norm(array, axis=1), 1, atol=0.001)
        )

    for i, path in enumerate(paths):
        try:
            with np.load(path, allow_pickle=False) as archive:
                candidate = archive["features"]
                if (
                    archive["input"].item() == frame_hashes[i]
                    and archive["config"].item() == config_key
                    and archive["sha256"].item()
                    == hashlib.sha256(candidate.tobytes()).hexdigest()
                    and valid(candidate)
                ):
                    stored[i] = candidate
                    continue
        except (OSError, ValueError, EOFError, KeyError, TypeError, zipfile.BadZipFile):
            pass
        missing.append(i)
    for start in range(0, len(missing), batch):
        selected = missing[start : start + batch]
        x = torch.from_numpy(
            np.stack(
                [
                    checked_clips(rows[i]["frames_path"], frame_hashes[i])
                    for i in selected
                ]
            )
        )
        value = encoder.frames(x).cpu().numpy()
        for i, v in zip(selected, value, strict=True):
            if not valid(v):
                raise ValueError(
                    f"invalid frame embeddings for {rows[i]['frames_path']}"
                )
            stream = io.BytesIO()
            np.savez(
                stream,
                features=v,
                input=frame_hashes[i],
                config=config_key,
                sha256=hashlib.sha256(v.tobytes()).hexdigest(),
            )
            atomic_bytes(paths[i], stream.getvalue())
            stored[i] = v
        if (start // batch) % 12 == 0:
            print(
                f"{role}: {start + len(selected)}/{len(missing)} uncached clips",
                flush=True,
            )
    return torch.from_numpy(np.stack(stored))


def score(pred, gold, subjects, keys):
    pred, gold = np.asarray(pred), np.asarray(gold)
    cm = np.zeros((len(keys), len(keys)), np.int64)
    np.add.at(cm, (gold, pred), 1)
    by_actor = np.array(
        [
            [np.sum((pred == gold) & (subjects == s)), np.sum(subjects == s)]
            for s in np.unique(subjects)
        ]
    )
    draws = np.random.default_rng(546).integers(
        len(by_actor), size=(1000, len(by_actor))
    )
    sums = by_actor[draws].sum(1)
    ci = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return {
        "accuracy": float(np.mean(pred == gold)),
        "accuracy_ci95_actor_bootstrap": ci.tolist(),
        "macro_f1": float(
            np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1)))
        ),
        "labels": keys,
        "confusion_true_by_prediction": cm.tolist(),
    }


def selection_threshold(confidence, correct, cfg):
    # Threshold is selected entirely on development actors; skipped if no support.
    for t in cfg["teacher_filter_grid"]:
        mask = confidence >= t
        if (
            mask.sum() >= min(12, len(mask))
            and float(correct[mask].float().mean()) >= cfg["minimum_dev_precision"]
        ):
            return t
    return None


def retrieval(rows, vectors, query_vectors, queries, truth):
    test = [r for r in rows if r["split"] == "test"]
    out = []
    for query, vec in zip(queries, query_vectors, strict=True):
        relevant = {
            r["clip_id"]
            for r in test
            if all(
                truth[r["clip_id"]][k] == query[k]
                for k in ("action", "scene")
                if k in query
            )
        }
        if not relevant:
            raise ValueError(f"no relevant clips for {query}")
        results = {}
        for mode in ("semantic", "structured", "hybrid"):
            filters = (
                {k: query[k] for k in ("action", "scene") if k in query}
                if mode != "semantic"
                else {}
            )
            start = time.perf_counter()
            selected = rank(
                rows,
                vectors,
                None if mode == "structured" else vec,
                **filters,
                split="test",
                limit=len(test),
            )
            elapsed = (time.perf_counter() - start) * 1000
            hits = np.asarray([r["clip_id"] in relevant for r in selected], dtype=bool)
            precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
            results[mode] = {
                "p_at_5": float(hits[:5].sum() / 5),
                "ap": float(precision[hits].sum() / len(relevant)),
                "recall_at_5": float(hits[:5].sum() / len(relevant)),
                "candidates_returned": len(hits),
                "ranking_ms_excluding_text_encoding": elapsed,
            }
        out.append(
            {
                "query": query,
                "relevant_test_clips": len(relevant),
                "measurements": results,
            }
        )
    return out


def profile_annotation(encoder, adapter, prompts, scale, rows, batch, device):
    # One deterministic subset per encoder. Includes decode-cache read, resize,
    # transfers, image forward, host adapter and probabilities; weights resident.
    ordered = sorted(
        rows, key=lambda r: hashlib.sha256(r["clip_id"].encode()).digest()
    )[: min(32, len(rows))]

    def once():
        for i in range(0, len(ordered), batch):
            x = torch.from_numpy(
                np.stack(
                    [checked_clips(r["frames_path"]) for r in ordered[i : i + batch]]
                )
            )
            projected = adapter(encoder.frames(x).cpu())
            for p in prompts:
                (scale * projected @ p.T).softmax(-1)
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    durations = []
    cpu_seconds = []
    with torch.no_grad():
        once()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            start = time.perf_counter()
            cpu_start = time.process_time()
            once()
            durations.append(time.perf_counter() - start)
            cpu_seconds.append(time.process_time() - cpu_start)
    video_hours = sum(r["end_s"] - r["start_s"] for r in ordered) / 3600
    return {
        "clips": len(ordered),
        "frames": 8 * len(ordered),
        "batch_clips": batch,
        "represented_video_hours": video_hours,
        "wall_seconds": durations,
        "process_cpu_seconds": cpu_seconds,
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated()
        if device.startswith("cuda")
        else None,
        "median_wall_seconds_per_video_hour": float(np.median(durations) / video_hours),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }


def profile_saved(args):
    """Measure a previously published model during an isolated hardware window."""
    from .vision_models import Annotator

    report = json.loads(args.report.read_text())
    rows, manifest_hash = load_rows(args.manifest, args.data_root)
    if (
        manifest_hash != report["manifest_sha256"]
        or (args.root / "index/CURRENT").read_text().strip() != report["generation"]
    ):
        raise ValueError(
            "profile corpus or generation does not match the recorded experiment"
        )
    if args.device != report["device"]:
        raise ValueError("profile device differs from study device")
    torch.set_num_threads(2)
    for role in ("teacher", "student"):
        annotation = Annotator(args.root / "index", role=role, device=args.device)
        if annotation.version != report[
            "generation"
        ] or annotation.frames_digest != digest([r["frames_sha256"] for r in rows]):
            raise ValueError(
                "profile inputs or adapter differ from recorded generation"
            )
        report[f"{role}_annotation_cost"] = profile_annotation(
            annotation.encoder,
            annotation.adapter,
            list(annotation.prompts.values()),
            annotation.encoder.scale(),
            rows,
            args.batch,
            args.device,
        )
        print(f"profiled {role}", flush=True)
        del annotation
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    write_report(args.report, report)


def run(args):
    config_bytes = args.config.read_bytes()
    cfg = json.loads(config_bytes)
    rows, manifest_hash = load_rows(args.manifest, args.data_root)
    args.root.mkdir(parents=True, exist_ok=True)
    frame_hashes = [row["frames_sha256"] for row in rows]
    cfg_digest = hashlib.sha256(config_bytes).hexdigest()
    domains = ["action", "scene"]
    labels = [list(cfg[k]) for k in domains]
    gold = [
        torch.tensor([keys.index(r[col]) for r in rows])
        for keys, col in zip(labels, ("label", "scene"), strict=True)
    ]
    split = np.array([r["split"] for r in rows])
    subject = np.array([r["subject"] for r in rows])
    actors = sorted(
        set(subject[split == "train"]),
        key=lambda s: hashlib.sha256(s.encode()).digest(),
    )
    if len(actors) < 2:
        raise ValueError(
            "need distinct training actors for fitting and pseudo-label generation"
        )
    supervised = np.isin(subject, actors[::2])
    pseudo_pool = np.isin(subject, actors[1::2])
    dev, test = split == "dev", split == "test"
    metrics, texts = {}, [q["text"] for q in cfg["queries"]]
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    index_root = args.root / "index"
    index_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=index_root) as tmp:
        staging = Path(tmp)
        keep = None
        soft = None
        encoder_digests = {}
        for role in ("teacher", "student"):
            print("loading", role, flush=True)
            encoder = Encoder(
                args.root / "models" / role / cfg[role]["revision"],
                args.device,
                cfg[role],
            )
            encoder_digests[role] = encoder.bundle_digest
            metrics[f"{role}_parameter_count"] = sum(
                p.numel() for p in encoder.model.parameters()
            )
            features_ = features(
                encoder, cfg, role, args.root, rows, frame_hashes, args.batch
            )
            prompts = [
                encoder.text(list(cfg[k].values())).cpu().clone() for k in domains
            ]
            scale = encoder.scale()
            if role == "teacher":
                adapter = train_adapter(
                    features_[supervised],
                    prompts,
                    [y[supervised] for y in gold],
                    cfg,
                    scale=scale,
                )
            else:
                if keep is None or soft is None:
                    raise RuntimeError(
                        "teacher targets are required before distillation"
                    )
                adapter = train_adapter(
                    features_[keep], prompts, None, cfg, scale=scale, soft_targets=soft
                )
            with torch.no_grad():
                embedding = adapter(features_)
                metrics[f"{role}_trainable_adapter_parameters"] = sum(
                    p.numel() for p in adapter.parameters()
                )
                baseline = F.normalize(features_.mean(1), dim=-1)
                logits = [scale * embedding @ p.T for p in prompts]
                probabilities = [v.softmax(-1) for v in logits]
                approaches = {
                    "single_middle_frame": features_[:, 4],
                    "mean_of_frames": baseline,
                    "temporal_adapter": embedding,
                    "adapter_repeated_middle_frame": adapter(
                        features_[:, 4:5].expand(-1, 8, -1)
                    ),
                }
                for approach, project in approaches.items():
                    metrics[f"{role}_{approach}"] = {
                        domain: score(
                            (project[test] @ p.T).argmax(-1).numpy(),
                            y[test].numpy(),
                            subject[test],
                            keys,
                        )
                        for domain, p, y, keys in zip(
                            domains, prompts, gold, labels, strict=True
                        )
                    }
            torch.save(adapter.state_dict(), staging / f"{role}-adapter.pt")
            if not args.skip_profile:
                metrics[f"{role}_annotation_cost"] = profile_annotation(
                    encoder, adapter, prompts, scale, rows, args.batch, args.device
                )
            if role == "teacher":
                # Calibrate each taxonomy axis on disjoint actors then require both
                # thresholds for distilled examples. No publisher labels enter KL.
                thresholds = [
                    selection_threshold(
                        probs[dev].max(-1).values, probs[dev].argmax(-1) == y[dev], cfg
                    )
                    for probs, y in zip(probabilities, gold, strict=True)
                ]
                if any(t is None for t in thresholds):
                    raise ValueError(
                        f"insufficient development precision for pseudo-labels: {thresholds}"
                    )
                keep = torch.as_tensor(pseudo_pool)
                for prob, th in zip(probabilities, thresholds, strict=True):
                    keep = keep & (prob.max(-1).values >= th)
                if keep.sum() < 2:
                    raise ValueError("too few accepted pseudo-labels")
                soft = [(v[keep] / cfg["temperature"]).softmax(-1) for v in logits]
                teacher_probs = [p.numpy().copy() for p in probabilities]
                vectors = embedding.numpy().copy()
                queries = encoder.text(texts).cpu().numpy().copy()
                metrics["pseudo_labels"] = {
                    "dev_precision_target": cfg["minimum_dev_precision"],
                    "thresholds_action_scene": thresholds,
                    "pool_clips": int(pseudo_pool.sum()),
                    "accepted": int(keep.sum()),
                    "fit_actors": actors[::2],
                    "distillation_actors": actors[1::2],
                    "audit_accuracy_train_only": [
                        float((p[keep].argmax(-1) == y[keep]).float().mean())
                        for p, y in zip(probabilities, gold, strict=True)
                    ],
                }
            del encoder
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        np.save(staging / "vectors.npy", vectors)
        np.save(staging / "queries.npy", queries)
        meta = {
            "taxonomy": {k: cfg[k] for k in domains},
            "teacher": cfg["teacher"],
            "student": cfg["student"],
            "encoder_digests": encoder_digests,
            "adapter_rank": cfg["adapter_rank"],
            "label_order": {
                domain: keys for domain, keys in zip(domains, labels, strict=True)
            },
            "query_text": texts,
            "manifest_sha256": manifest_hash,
            "config_sha256": cfg_digest,
            "taxonomy_version": cfg["schema"],
            "frames_sha256": hashlib.sha256(json_bytes(frame_hashes)).hexdigest(),
            "vectors_sha256": sha(staging / "vectors.npy"),
            "teacher_adapter_sha256": sha(staging / "teacher-adapter.pt"),
            "student_adapter_sha256": sha(staging / "student-adapter.pt"),
            "queries_sha256": sha(staging / "queries.npy"),
        }
        records = []
        for i, r in enumerate(rows):
            public = {
                k: r[k]
                for k in (
                    "clip_id",
                    "recording_id",
                    "source_path",
                    "start_s",
                    "end_s",
                    "split",
                )
            }
            public.update(
                taxonomy_version=cfg["schema"], evidence_kind="model_estimate"
            )
            for domain, prob, keys in zip(domains, teacher_probs, labels, strict=True):
                public[f"predicted_{domain}"] = keys[int(prob[i].argmax())]
                public[f"{domain}_confidence"] = float(prob[i].max())
            records.append(public)
        (staging / "rows.jsonl").write_bytes(
            b"".join(json_bytes(r) + b"\n" for r in records)
        )
        meta["rows_sha256"] = sha(staging / "rows.jsonl")
        generation = digest(meta)
        write_report(staging / "index.json", meta)
        metrics["retrieval"] = retrieval(
            records,
            vectors,
            queries,
            cfg["queries"],
            {r["clip_id"]: {"action": r["label"], "scene": r["scene"]} for r in rows},
        )
        dest = index_root / generation
        publish_generation(staging, dest)
        atomic_bytes(index_root / "CURRENT", generation.encode())
        metrics.update(
            {
                "generation": generation,
                "config_sha256": cfg_digest,
                "manifest_sha256": manifest_hash,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "device": args.device,
                "device_name": torch.cuda.get_device_name(args.device)
                if args.device.startswith("cuda")
                else platform.processor(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "platform": platform.platform(),
                "taxonomy": cfg["schema"],
                "clip_counts": {
                    s: int((split == s).sum()) for s in ("train", "dev", "test")
                },
                "encoder_parameters": {
                    "teacher_revision": cfg["teacher"]["revision"],
                    "student_revision": cfg["student"]["revision"],
                },
            }
        )
        write_report(args.report, metrics)
        print(f"published {generation}; measurements at {args.report}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("work/clips.jsonl"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path.cwd(),
        help="root for relative clip paths in the manifest",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/vision.json"))
    parser.add_argument("--root", type=Path, default=Path("work/vision"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/vision-results.json")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--skip-profile", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.profile_only:
        profile_saved(args)
    else:
        run(args)
