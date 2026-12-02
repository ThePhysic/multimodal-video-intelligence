"""Run the predeclared failure-driven, actor-disjoint KTH perception study."""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .artifacts import atomic_bytes, digest, file_digest, publication_lock, publish_files, read_rows, scoped, write_json
from .curation import check_splits, export_dataset, open_dataset
from .perception import ARCHITECTURE, CLASSES, TemporalCNN, preprocess, read_clip


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Clips:
    def __init__(self, root, rows, *, cache=True, verify_frames=True):
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("empty data split")
        self.paths = [scoped(root, r["frames_path"]) for r in self.rows]
        self.hashes = [r["frames_sha256"] for r in self.rows] if verify_frames else None
        if self.hashes is not None and any(not isinstance(sha, str) for sha in self.hashes):
            raise ValueError("expected a frame tensor SHA-256 for each clip")
        self.arrays = (
            torch.stack([self.read(i) for i in range(len(self.rows))]) if cache else None
        )

    def read(self, i):
        expected = self.hashes[i] if self.hashes is not None else None
        return read_clip(self.paths[i], expected_sha256=expected)

    def batch(self, indices, device):
        rgb = (
            self.arrays[indices]
            if self.arrays is not None
            else torch.stack([self.read(i) for i in indices])
        )
        return preprocess(rgb.to(device))

    def targets(self, indices, device):
        return torch.tensor(
            [CLASSES.index(self.rows[i]["label"]) for i in indices], device=device
        )


def configure(seed, device):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def train(model, data, device, cfg, epochs):
    model.train()
    rng = torch.Generator().manual_seed(cfg["training_seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    history = []
    for epoch in range(epochs):
        batches = torch.randperm(len(data.rows), generator=rng).split(cfg["batch_size"])
        total_loss = torch.zeros((), device=device)
        for batch in batches:
            x, y = data.batch(batch, device), data.targets(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)
        history.append(
            {"epoch": epoch + 1, "loss": float(total_loss.cpu()) / len(data.rows)}
        )
    return history


@torch.inference_mode()
def outputs(model, data, device):
    model.eval()
    embeddings, probs = [], []
    for indices in torch.arange(len(data.rows)).split(32):
        features = model.encode(data.batch(indices, device))
        embeddings.append(F.normalize(features, dim=-1).cpu().numpy())
        probs.append(model.head(features).softmax(dim=-1).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(probs)


def gold(rows):
    return np.array([CLASSES.index(row["label"]) for row in rows])


def confusion(labels, predictions):
    n = len(CLASSES)
    return np.bincount(n * labels + predictions, minlength=n * n).reshape(n, n)


def retrieve_failures(
    dev_rows, dev_features, dev_probs, pool_features, pool_probs, budget
):
    y, pred = gold(dev_rows), dev_probs.argmax(1)
    counts = confusion(y, pred)
    np.fill_diagonal(counts, 0)
    if counts.max() == 0:
        raise ValueError("no observed development error to mine")
    actual, mistaken = np.unravel_index(counts.argmax(), counts.shape)
    failures = np.flatnonzero((y == actual) & (pred == mistaken))
    similarities = (pool_features @ dev_features[failures].T).max(1)
    ambiguity = 1 - np.abs(pool_probs[:, actual] - pool_probs[:, mistaken])
    relevant = pool_probs[:, actual] + pool_probs[:, mistaken]
    scores = (similarities + 1) * 0.5 * ambiguity * relevant
    picks = np.argsort(-scores, kind="stable")[:budget]
    return picks, {
        "true_class": CLASSES[actual],
        "mistaken_class": CLASSES[mistaken],
        "development_queries": [dev_rows[i]["clip_id"] for i in failures],
        "rule": "nearest development failure cosine rescaled to [0,1] times pair ambiguity times pair probability",
        "acquisition_scores": [float(scores[i]) for i in picks],
    }


def assess(rows, predictions, focus, cfg):
    y = gold(rows)
    mask = y == CLASSES.index(focus)
    if not mask.any():
        raise ValueError(f"test set has no examples of the development-selected failure class {focus}")
    people = np.array([r["subject"] for r in rows])
    subjects = sorted(set(people))
    # Paired cluster bootstrap weights each sampled subject's *whole* set of clips.
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(len(subjects), size=(cfg["bootstrap_draws"], len(subjects)))
    out = {}
    for name, pred in predictions.items():
        out[name] = {
            "accuracy": float(np.mean(y == pred)),
            "failure_class_recall": float(np.mean(y[mask] == pred[mask])),
            "confusion_true_by_pred": confusion(y, pred).tolist(),
        }
    effects = {}
    for reference in ("baseline", "random"):
        delta = (predictions["targeted"] == y).astype(int) - (
            predictions[reference] == y
        )
        effects[reference] = {}
        for metric, subset in (
            ("overall", np.ones(len(y), dtype=bool)),
            ("failure_class", mask),
        ):
            numer = np.array([delta[(people == p) & subset].sum() for p in subjects])
            denom = np.array([((people == p) & subset).sum() for p in subjects])
            totals = denom[draws].sum(1)
            samples = numer[draws].sum(1)[totals > 0] / totals[totals > 0]
            effects[reference][metric] = {
                "difference": float(delta[subset].mean()),
                "subject_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
    return {
        "models": out,
        "targeted_minus": effects,
        "subjects": subjects,
        "clips": len(rows),
    }


def save_model(root, name, model, dataset, cfg):
    record = {
        "architecture": ARCHITECTURE,
        "classes": list(CLASSES),
        "dataset_digest": dataset.stem,
        "protocol_digest": digest(cfg),
        "training_arm": name,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    stream = io.BytesIO()
    torch.save(record, stream)
    path = root / "work/models" / f"{name}.pt"
    atomic_bytes(path, stream.getvalue())
    return path


def run(root: Path, device_name: str):
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as staging:
        return _run(root, device_name, Path(staging))


def _run(root: Path, device_name: str, staged: Path):
    cfg = json.loads((root / "configs/perception.json").read_text())
    device = torch.device(device_name)
    configure(cfg["training_seed"], device)
    catalog = root / "work/clips.jsonl"
    catalog_id = file_digest(catalog)
    rows = sorted(read_rows(catalog, expected_sha256=catalog_id), key=lambda row: row["clip_id"])
    check_splits(rows)
    if tuple(cfg["classes"]) != CLASSES:
        raise ValueError("protocol class order differs from the model")
    for key in ("budget_clips", "batch_size", "base_epochs", "update_epochs", "bootstrap_draws"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not math.isfinite(cfg["learning_rate"]) or cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    training = {r["subject"] for r in rows if r["split"] == "train"}
    seed_subjects, pool_subjects = set(cfg["base_subjects"]), set(cfg["pool_subjects"])
    if (not seed_subjects or not pool_subjects or seed_subjects & pool_subjects
            or not (seed_subjects | pool_subjects) <= training):
        raise ValueError("seed and pool subjects must be nonempty, disjoint groups of training subjects")
    seed = [
        r
        for r in rows
        if r["split"] == "train" and r["subject"] in cfg["base_subjects"]
    ]
    pool = [
        r
        for r in rows
        if r["split"] == "train" and r["subject"] in cfg["pool_subjects"]
    ]
    if len(pool) < cfg["budget_clips"]:
        raise ValueError("insufficient acquisition pool for declared budget")
    base_manifest = export_dataset(
        root, seed, {"method": "seed subjects", "protocol": cfg}
    )
    dev = Clips(root, [r for r in rows if r["split"] == "dev"])
    baseline = TemporalCNN().to(device)
    histories, training_times, paths = {}, {}, {}
    base_data = Clips(root, open_dataset(root, base_manifest))
    sync(device)
    start = time.perf_counter()
    histories["baseline"] = train(baseline, base_data, device, cfg, cfg["base_epochs"])
    sync(device)
    training_times["baseline"] = time.perf_counter() - start
    paths["baseline"] = save_model(staged, "baseline", baseline, base_manifest, cfg)
    dev_features, dev_probs = outputs(baseline, dev, device)
    pool_features, pool_probs = outputs(baseline, Clips(root, pool), device)
    budget = cfg["budget_clips"]
    targeted, failure = retrieve_failures(
        dev.rows, dev_features, dev_probs, pool_features, pool_probs, budget
    )
    random = np.random.default_rng(cfg["selection_seed"]).choice(
        len(pool), size=budget, replace=False
    )
    base_hash = file_digest(paths["baseline"])
    models = {"baseline": baseline}
    manifests = {"baseline": base_manifest.stem}
    selection_ids = {}
    for name, indices in (("random", random), ("targeted", targeted)):
        acquired = [pool[i] for i in indices]
        selection_ids[name] = [r["clip_id"] for r in acquired]
        selection = {
            "method": name,
            "selection_checkpoint_sha256": base_hash,
            "acquired": selection_ids[name],
            "budget_clips": budget,
            "details": failure
            if name == "targeted"
            else {"seed": cfg["selection_seed"]},
        }
        manifest = export_dataset(
            root, seed + acquired, selection, parent=base_manifest.stem
        )
        data = Clips(root, open_dataset(root, manifest))
        model = copy.deepcopy(baseline)
        sync(device)
        start = time.perf_counter()
        histories[name] = train(model, data, device, cfg, cfg["update_epochs"])
        sync(device)
        training_times[name] = time.perf_counter() - start
        paths[name] = save_model(staged, name, model, manifest, cfg)
        models[name], manifests[name] = model, manifest.stem
    # The test set is first opened for prediction after both update arms are frozen.
    test = Clips(root, [r for r in rows if r["split"] == "test"])
    probs = {name: outputs(model, test, device)[1] for name, model in models.items()}
    pred = {name: values.argmax(1) for name, values in probs.items()}
    result = assess(test.rows, pred, failure["true_class"], cfg)
    result.update(
        {
            "protocol": cfg,
            "split_counts": {
                s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")
            },
            "classes": CLASSES,
            "source_manifest_sha256": catalog_id,
            "failure": failure,
            "acquired": selection_ids,
            "manifests": manifests,
            "checkpoints": {n: file_digest(p) for n, p in paths.items()},
            "optimization_seconds": training_times,
            "epochs": histories,
            "versions": {
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu",
            },
        }
    )
    predictions_path = staged / "reports/perception/test_predictions.json"
    write_json(
        predictions_path,
        [
            {
                "clip_id": r["clip_id"],
                "recording_id": r["recording_id"],
                "subject": r["subject"],
                "label": r["label"],
                **{
                    name: {
                        "label": CLASSES[pred[name][i]],
                        "confidence": float(values[i].max()),
                    }
                    for name, values in probs.items()
                },
            }
            for i, r in enumerate(test.rows)
        ],
    )
    target = models["targeted"].cpu().eval()
    onnx = staged / "work/models/targeted.onnx"
    torch.onnx.export(
        target,
        torch.zeros(1, 8, 64, 64),
        str(onnx),
        dynamo=False,
        opset_version=17,
        input_names=["clips"],
        output_names=["logits"],
        dynamic_axes={"clips": {0: "batch"}, "logits": {0: "batch"}},
    )
    result["onnx_sha256"] = file_digest(onnx)
    result["test_predictions_sha256"] = file_digest(predictions_path)
    report = staged / "reports/perception/study.json"
    write_json(report, result)
    with publication_lock(root / "work"):
        if file_digest(catalog) != catalog_id:
            raise ValueError("source catalog changed during the perception study")
        artifacts = [*paths.values(), onnx, predictions_path, report]
        publish_files({root / src.relative_to(staged): src.read_bytes() for src in artifacts})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve(), args.device)["models"], indent=2))
