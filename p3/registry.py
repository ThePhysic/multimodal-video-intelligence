"""Content-addressed artifacts and a transactional local model registry."""

import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import torch

from .artifacts import canonical, digest, file_digest
from .perception import CLASSES, load_model


class Registry:
    def __init__(self, path: Path):
        self.path = path
        self.store = path / "store"
        self.store.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS models (version TEXT PRIMARY KEY, record TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS promotions (
                    seq INTEGER PRIMARY KEY, version TEXT NOT NULL REFERENCES models(version),
                    previous TEXT, action TEXT NOT NULL, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            """)

    def connect(self):
        db = sqlite3.connect(self.path / "registry.sqlite", timeout=15)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _store(self, source: Path):
        with tempfile.NamedTemporaryFile(dir=self.store, delete=False) as handle:
            temp = Path(handle.name)
        try:
            shutil.copyfile(source, temp)
            sha = file_digest(temp)
            destination = self.store / sha
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)
        return sha

    def register(
        self,
        checkpoint: Path,
        study_path: Path,
        manifest_path: Path,
        onnx: Path | None = None,
        *,
        expected_arm: str | None = None,
    ):
        from .curation import check_splits

        study_hash = self._store(study_path)
        manifest_hash = self._store(manifest_path)
        study = json.loads((self.store / study_hash).read_text())
        checkpoint_hash = self._store(checkpoint)
        saved = torch.load(
            self.store / checkpoint_hash, map_location="cpu", weights_only=True
        )
        reference = load_model(self.store / checkpoint_hash)
        if any(
            not torch.isfinite(t).all()
            for t in reference.state_dict().values()
            if t.is_floating_point()
        ):
            raise ValueError("checkpoint contains non-finite model parameters")
        arm = saved["training_arm"]
        if expected_arm is not None and arm != expected_arm:
            raise ValueError(f"checkpoint differs from the expected {expected_arm} arm")
        manifest = json.loads((self.store / manifest_hash).read_text())
        manifest_id = manifest.pop("sha256")
        if (
            manifest.get("schema") != "p3.clip-dataset/v1"
            or manifest_id != digest(manifest)
            or manifest_id != saved["dataset_digest"]
        ):
            raise ValueError("checkpoint dataset does not match supplied manifest")
        check_splits(manifest["clips"])
        if any(row["split"] != "train" for row in manifest["clips"]):
            raise ValueError("model registration requires a training-only dataset")
        if (
            study["checkpoints"][arm] != checkpoint_hash
            or study["manifests"][arm] != manifest_id
            or saved["protocol_digest"] != digest(study["protocol"])
        ):
            raise ValueError("study, checkpoint and dataset identities disagree")
        record = {
            "schema": "p3.model/v1",
            "architecture": saved["architecture"],
            "classes": list(CLASSES),
            "arm": arm,
            "checkpoint": checkpoint_hash,
            "manifest": manifest_hash,
            "dataset_id": manifest_id,
            "study": study_hash,
            "metrics": study["models"][arm],
            "license": manifest["license"],
            "input": "RGB uint8 [batch,8,64,64,3]",
        }
        if onnx:
            import numpy as np
            from .backends import OnnxBackend

            engine_id = self._store(onnx)
            if (
                arm in ("targeted", "curated")
                and study.get("onnx_sha256", engine_id) != engine_id
            ):
                raise ValueError("ONNX export does not match the training study")
            backend = OnnxBackend(self.store / engine_id)
            rng = torch.Generator().manual_seed(901)
            for batch in (1, 2):
                pixels = torch.rand((batch, 8, 64, 64), generator=rng)
                with torch.inference_mode():
                    expected = reference(pixels).numpy()
                actual = backend.predict(pixels.numpy())
                if (
                    actual.shape != expected.shape
                    or not np.isfinite(actual).all()
                    or not np.isfinite(expected).all()
                    or not np.allclose(actual, expected, rtol=1e-4, atol=1e-5)
                ):
                    raise ValueError(
                        "ONNX export differs from the perception checkpoint"
                    )
            record["onnx"] = engine_id
        version = digest(record)
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO models VALUES (?, ?)",
                (version, canonical(record).decode()),
            )
        return version

    def get(self, version=None):
        with closing(self.connect()) as db:
            if version is None:
                row = db.execute(
                    "SELECT version FROM promotions ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    raise LookupError("no active deployment")
                version = row[0]
            row = db.execute(
                "SELECT record FROM models WHERE version=?", (version,)
            ).fetchone()
        if row is None:
            raise LookupError(f"unknown model version {version}")
        record = json.loads(row[0])
        if digest(record) != version:
            raise ValueError("model registry integrity failure")
        return {"version": version, **record}

    def verified(self, sha):
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("invalid artifact SHA-256")
        path = self.store / sha
        if file_digest(path) != sha:
            raise ValueError(f"registry artifact changed: {sha}")
        return path

    def promote(self, version=None):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute(
                "SELECT version, previous FROM promotions ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            action = "promote" if version is not None else "rollback"
            if version is None:
                if not last or not last[1]:
                    raise LookupError("no previous deployment")
                version = last[1]
            record = self.get(version)
            for key in ("checkpoint", "manifest", "study", "onnx"):
                if key in record:
                    self.verified(record[key])
            if not last or last[0] != version:
                db.execute(
                    "INSERT INTO promotions(version, previous, action) VALUES (?, ?, ?)",
                    (version, last[0] if last else None, action),
                )
        return version
