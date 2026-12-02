"""Local clip retrieval. Public search never reads publisher relevance labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from .artifacts import digest, file_digest


def stable_order(rows):
    """Tie breaks must not depend on action names embedded in KTH filenames."""
    return np.asarray([hashlib.sha256(r["clip_id"].encode()).hexdigest() for r in rows])


def rank(
    rows,
    vectors,
    query_vector=None,
    *,
    action=None,
    scene=None,
    split=None,
    limit=10,
    offset=0,
):
    if limit < 0 or offset < 0:
        raise ValueError("limit and offset must be nonnegative")
    scores = np.zeros(len(rows)) if query_vector is None else vectors @ query_vector
    mask = np.array(
        [
            (action is None or r["predicted_action"] == action)
            and (scene is None or r["predicted_scene"] == scene)
            and (split is None or r["split"] == split)
            for r in rows
        ],
        dtype=bool,
    )
    indices = np.flatnonzero(mask)
    order = np.lexsort((stable_order(rows)[indices], -scores[indices]))
    return [
        dict(rows[i], score=float(scores[i]))
        for i in indices[order][offset : offset + limit]
    ]


class SearchIndex:
    """An immutable index generation. Construct again to pick up a new generation."""

    def __init__(self, index_dir=Path("work/vision/index"), *, device="cpu"):
        self.root = Path(index_dir)
        gen = (self.root / "CURRENT").read_text().strip()
        if len(gen) != 64 or any(c not in "0123456789abcdef" for c in gen):
            raise ValueError("invalid generation")
        self.directory = self.root / gen
        self.meta = json.loads((self.directory / "index.json").read_text())
        if digest(self.meta) != gen:
            raise ValueError("index metadata digest mismatch")
        for name, key in [
            ("vectors.npy", "vectors_sha256"),
            ("queries.npy", "queries_sha256"),
            ("rows.jsonl", "rows_sha256"),
        ]:
            if file_digest(self.directory / name) != self.meta[key]:
                raise ValueError(f"index artifact digest mismatch: {name}")
        self.rows = [
            dict(json.loads(s), annotation_version=gen)
            for s in (self.directory / "rows.jsonl").read_text().splitlines()
        ]
        self.vectors = np.load(self.directory / "vectors.npy", mmap_mode="r")
        if len(self.rows) != len(self.vectors):
            raise ValueError("index row and vector generation mismatch")
        self.queries = dict(
            zip(
                self.meta["query_text"],
                np.load(self.directory / "queries.npy"),
                strict=True,
            )
        )
        self.device = device
        self._encoder = None

    def search(
        self, query="", *, action=None, scene=None, split=None, limit=10, offset=0
    ):
        if action is not None and action not in self.meta["taxonomy"]["action"]:
            raise ValueError("unknown action")
        if scene is not None and scene not in self.meta["taxonomy"]["scene"]:
            raise ValueError("unknown scene")
        if split is not None and split not in ("train", "dev", "test"):
            raise ValueError("unknown split")
        query = query.strip()
        vector = self.queries.get(query)
        if query and vector is None:
            from .vision_models import Encoder

            if self._encoder is None:
                spec = self.meta["teacher"]
                model_dir = self.root.parent / "models" / "teacher" / spec["revision"]
                self._encoder = Encoder(model_dir, self.device)
            vector = self._encoder.text([query])[0].cpu().numpy()
        return rank(
            self.rows,
            self.vectors,
            vector,
            action=action,
            scene=scene,
            split=split,
            limit=limit,
            offset=offset,
        )


def search(
    query="",
    *,
    action=None,
    scene=None,
    split=None,
    limit=10,
    offset=0,
    index_dir=Path("work/vision/index"),
    device="cpu",
):
    return SearchIndex(index_dir, device=device).search(
        query, action=action, scene=scene, split=split, limit=limit, offset=offset
    )
