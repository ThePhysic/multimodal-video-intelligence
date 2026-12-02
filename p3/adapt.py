"""Train a perception checkpoint from a verified researcher-selected manifest."""

import io
import json
import tempfile
from pathlib import Path

import torch

from .artifacts import atomic_bytes, digest, file_digest, read_rows, write_json
from .curation import check_splits, open_dataset
from .perception import ARCHITECTURE, CLASSES, TemporalCNN, load_model
from .study import Clips, configure, confusion, gold, outputs, train


def adapt(root, manifest, *, device_name="cpu", epochs=5, parent_version=None):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    rows = open_dataset(root, manifest)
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
    data_id = json.loads(manifest.read_text())["sha256"]
    cfg = {
        "method": "researcher-selected manifest",
        "training_seed": 829,
        "learning_rate": 0.002,
        "batch_size": 32,
        "epochs": epochs,
        "parent_version": parent_version,
        "dataset": data_id,
        "device": device_name,
        "torch": str(torch.__version__),
        "architecture": ARCHITECTURE,
    }
    run_id = digest(cfg)
    base = root / "work/experiments"
    final = base / run_id
    if (final / "study.json").is_file():
        return {"run": run_id, "directory": str(final), "cached": True}
    device = torch.device(device_name)
    configure(cfg["training_seed"], device)
    if parent_version:
        from .registry import Registry

        registry = Registry(root / "work/registry")
        record = registry.get(parent_version)
        model = load_model(registry.verified(record["checkpoint"]), device)
    else:
        model = TemporalCNN().to(device)
    history = train(model, Clips(root, rows), device, cfg, epochs)
    dev = Clips(root, [r for r in corpus if r["split"] == "dev"])
    pred = outputs(model, dev, device)[1].argmax(1)
    y = gold(dev.rows)
    metrics = {
        "split": "dev",
        "accuracy": float((y == pred).mean()),
        "clips": len(y),
        "confusion_true_by_pred": confusion(y, pred).tolist(),
    }
    base.mkdir(parents=True, exist_ok=True)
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
        atomic_bytes(staged / "manifest.json", manifest.read_bytes())
        write_json(
            staged / "study.json",
            {
                "protocol": cfg,
                "manifests": {"curated": data_id},
                "checkpoints": {"curated": file_digest(target)},
                "models": {"curated": metrics},
                "history": history,
            },
        )
        try:
            staged.rename(final)
        except OSError:
            if not (final / "study.json").is_file():
                raise
    return {"run": run_id, "directory": str(final), "validation": metrics}
