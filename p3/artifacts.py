"""Portable artifact identities and atomic local publication."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path


def canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path: Path, *, expected_sha256: str | None = None) -> list[dict]:
    if expected_sha256 is not None:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"catalog generation mismatch: {path}")
        return [json.loads(line) for line in content.splitlines() if line.strip()]
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


@contextmanager
def publication_lock(directory: Path):
    """Serialize publication across local processes, releasing the lock on exit."""
    with closing(sqlite3.connect(directory / ".publication.sqlite", timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        yield


@contextmanager
def exclusive_text_output(path: Path):
    """Publish a completed UTF-8 file once, even with concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    stream = tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".partial", mode="w", encoding="utf-8", newline="\n", delete=False
    )
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic_bytes(
        path,
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n",
    )


def publish_files(members: dict[Path, bytes]) -> None:
    """Publish a small ordered bundle under its caller's publication lock."""
    previous = {path: path.read_bytes() if path.exists() else None for path in members}
    published = []
    try:
        for path, content in members.items():
            atomic_bytes(path, content)
            published.append(path)
    except BaseException:
        for path in reversed(published):
            if previous[path] is None:
                path.unlink()
            else:
                atomic_bytes(path, previous[path])
        raise


def scoped(root: Path, relative: str) -> Path:
    """Resolve a source reference inside its declared root, including symlinks."""
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"expected a relative artifact path, got {relative!r}")
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"artifact outside configured root: {relative!r}")
    return path
