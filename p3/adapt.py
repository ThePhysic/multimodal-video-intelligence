"""Train a perception checkpoint from a verified researcher-selected manifest."""

import io
import json
import os
import platform
import tempfile
from pathlib import Path

import torch

from .artifacts import atomic_bytes, digest, file_digest, publication_lock, read_rows, write_json
from .curation import check_splits, open_manifest
from .perception import ARCHITECTURE, CLASSES, TemporalCNN, load_model
from .study import Clips, configure, confusion, gold, outputs, train


RUN_FILES = ("manifest.json", "model.pt", "model.onnx", "study.json")
IMPLEMENTATION_SHA256 = digest({
    name: Path(__file__).with_name(name).read_text(encoding="utf-8")
    for name in ("adapt.py", "study.py", "perception.py")
})


def verify_run(directory, run_id):
    study = json.loads((directory / "study.json").read_bytes())
    protocol = study["protocol"]
    if digest(protocol) != run_id:
        raise ValueError("curated study protocol does not match the run ID")
    if "validation_sha256" in protocol:
        checksums = json.loads((directory / "checksums.json").read_bytes())
        if checksums != {name: file_digest(directory / name) for name in RUN_FILES}:
            raise ValueError("curated run files failed integrity check")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    claimed = manifest.pop("sha256")
    if (claimed != digest(manifest) or claimed != protocol["dataset"]
            or claimed != study["manifests"]["curated"]):
        raise ValueError("curated run dataset identity mismatch")
    if study["checkpoints"]["curated"] != file_digest(directory / "model.pt"):
        raise ValueError("curated run checkpoint changed")
    onnx_hash = file_digest(directory / "model.onnx")
    if "onnx_sha256" in study and study["onnx_sha256"] != onnx_hash:
        raise ValueError("curated run ONNX export changed")
    return study


def _cached(directory, run_id):
    if directory.exists():
        try:
            return verify_run(directory, run_id)["models"]["curated"]
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            # Rebuild a damaged run from its verified inputs in fresh staging.
            return None
    return None


def adapt(root, manifest, *, device_name="cpu", epochs=5, parent_version=None):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    dataset = open_manifest(root, manifest)
    rows = dataset["clips"]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("training manifests may contain only training subjects")
    corpus = read_rows(root / "work/clips.jsonl")
    check_splits(corpus)
    known = {r["clip_id"]: r for r in corpus}
    for row in rows:
        if known.get(row["clip_id"]) != row:
            raise ValueError(
                f"clip does not match the registered corpus: {row['clip_id']}"
            )
    data_id = dataset["sha256"]
    dev_rows = sorted((r for r in corpus if r["split"] == "dev"), key=lambda r: r["clip_id"])
    dev = Clips(root, dev_rows)
    device = torch.device(device_name)
    cfg = {
        "method": "researcher-selected manifest",
        "training_seed": 829,
        "learning_rate": 0.002,
        "batch_size": 32,
        "epochs": epochs,
        "parent_version": parent_version,
        "dataset": data_id,
        "validation_sha256": digest(dev_rows),
        "device": device_name,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "implementation_sha256": IMPLEMENTATION_SHA256,
        "torch": str(torch.__version__),
        "architecture": ARCHITECTURE,
    }
    run_id = digest(cfg)
    base = root / "work/experiments"
    base.mkdir(parents=True, exist_ok=True)
    final = base / run_id
    with publication_lock(base):
        metrics = _cached(final, run_id)
    if metrics is not None:
        return {"run": run_id, "directory": str(final), "cached": True, "validation": metrics}
    configure(cfg["training_seed"], device)
    if parent_version:
        from .registry import Registry

        registry = Registry(root / "work/registry")
        record = registry.get(parent_version)
        model = load_model(registry.verified(record["checkpoint"]), device)
    else:
        model = TemporalCNN().to(device)
    history = train(model, Clips(root, rows), device, cfg, epochs)
    pred = outputs(model, dev, device)[1].argmax(1)
    y = gold(dev.rows)
    metrics = {
        "split": "dev",
        "accuracy": float((y == pred).mean()),
        "clips": len(y),
        "confusion_true_by_pred": confusion(y, pred).tolist(),
    }
    with tempfile.TemporaryDirectory(dir=base) as staging:
        staged = Path(staging) / "run"
        staged.mkdir()
        stream = io.BytesIO()
        torch.save(
            {
                "architecture": ARCHITECTURE,
                "classes": list(CLASSES),
                "training_arm": "curated",
                "dataset_digest": data_id,
                "protocol_digest": digest(cfg),
                "state_dict": model.cpu().state_dict(),
            },
            stream,
        )
        target = staged / "model.pt"
        atomic_bytes(target, stream.getvalue())
        torch.onnx.export(
            model.eval(),
            torch.zeros(1, 8, 64, 64),
            str(staged / "model.onnx"),
            input_names=["clips"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={"clips": {0: "batch"}, "logits": {0: "batch"}},
        )
        write_json(staged / "manifest.json", dataset)
        write_json(
            staged / "study.json",
            {
                "protocol": cfg,
                "manifests": {"curated": data_id},
                "checkpoints": {"curated": file_digest(target)},
                "onnx_sha256": file_digest(staged / "model.onnx"),
                "models": {"curated": metrics},
                "history": history,
            },
        )
        write_json(staged / "checksums.json", {name: file_digest(staged / name) for name in RUN_FILES})
        with publication_lock(base):
            published = _cached(final, run_id)
            if published is not None:
                return {"run": run_id, "directory": str(final), "cached": True, "validation": published}
            if final.exists():
                for name in (*RUN_FILES, "checksums.json"):
                    os.replace(staged / name, final / name)
            else:
                staged.rename(final)
    return {"run": run_id, "directory": str(final), "validation": metrics}
