"""Fetch only the public, pinned CLIP files needed for local inference."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


def download(url, staged, size):
    if size < 8 * 1024**2:
        with urlopen(url, timeout=60) as response:
            staged.write_bytes(response.read())
        return
    chunk = 8 * 1024**2

    def get(start):
        end = min(size, start + chunk) - 1
        for attempt in range(4):
            try:
                request = Request(
                    f"{url}?range={start}-{end}",
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with urlopen(request, timeout=90) as response:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError("unexpected Content-Range")
                    data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise ValueError("incomplete range")
                with staged.open("r+b") as out:
                    out.seek(start)
                    out.write(data)
                return
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(get, range(0, size, chunk)):
            pass


def fetch(config, root):
    for role in ("teacher", "student"):
        spec = config[role]
        meta_url = f"https://huggingface.co/api/models/{spec['id']}/revision/{spec['revision']}?blobs=true"
        with urlopen(meta_url, timeout=60) as response:
            metadata = json.load(response)
        if metadata["sha"] != spec["revision"]:
            raise ValueError("model revision mismatch")
        dest = root / role / spec["revision"]
        dest.mkdir(parents=True, exist_ok=True)
        wanted = {
            "config.json",
            "tokenizer.json",
            "preprocessor_config.json",
            spec["weight"],
        }
        for item in metadata["siblings"]:
            name = item["rfilename"]
            if name not in wanted:
                continue
            wanted.remove(name)
            path = dest / name

            def correct(file):
                if not file.exists() or file.stat().st_size != item["size"]:
                    return False
                with file.open("rb") as handle:
                    if "lfs" in item:
                        return (
                            hashlib.file_digest(handle, "sha256").hexdigest()
                            == item["lfs"]["sha256"]
                        )
                    digest = hashlib.sha1(f"blob {item['size']}{chr(0)}".encode())
                    digest.update(handle.read())
                    return digest.hexdigest() == item["blobId"]

            if correct(path):
                continue
            url = (
                f"https://huggingface.co/{spec['id']}/resolve/{spec['revision']}/{name}"
            )
            with NamedTemporaryFile(dir=dest, delete=False) as temp:
                staged = Path(temp.name)
            try:
                download(url, staged, item["size"])
                if not correct(staged):
                    raise ValueError(f"invalid file digest for {name}")
                os.replace(staged, path)
            finally:
                staged.unlink(missing_ok=True)
            print(role, name, path.stat().st_size, flush=True)
        if wanted:
            raise ValueError(f"missing model files {wanted}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/vision.json"))
    parser.add_argument("--models", type=Path, default=Path("work/vision/models"))
    args = parser.parse_args()
    fetch(json.loads(args.config.read_text()), args.models)
