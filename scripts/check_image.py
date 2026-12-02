"""Boot the GPU image, predict a real flagship clip over HTTP, then stop the container."""

import argparse
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np


def command(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mount-source",
        action="store_true",
        help="test checkout changes against image dependencies",
    )
    args = parser.parse_args()
    root = Path.cwd()
    expected = json.loads((root / "reports/deployment/flagship.json").read_text())
    image = "p3-perception:kth-v1"
    mounts = (
        ["--mount", f"type=bind,source={root / 'p3'},target=/opt/p3/p3,readonly"]
        if args.mount_source
        else []
    )
    container = command(
        "run", "-d", "--rm", "--gpus", "all", "-p", "127.0.0.1::8781", *mounts, image
    )
    try:
        address = command("port", container, "8781/tcp")
        base = f"http://{address}"
        deadline = time.monotonic() + 90
        while True:
            try:
                with urlopen(base + "/ready", timeout=5) as response:
                    ready = json.load(response)
                break
            except (URLError, ConnectionError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)
        frame_bytes = (root / expected["source"]["frames_path"]).read_bytes()
        if (
            hashlib.sha256(frame_bytes).hexdigest()
            != expected["source"]["frames_sha256"]
        ):
            raise ValueError("flagship clip tensor changed")
        pixels = np.load(io.BytesIO(frame_bytes), allow_pickle=False)
        request = Request(
            base + "/predict",
            data=pixels.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
        )
        with urlopen(request, timeout=10) as response:
            prediction = json.load(response)
        reference = expected["updated_prediction"]
        if (
            ready["model_version"] != reference["model_version"]
            or prediction["model_version"] != reference["model_version"]
            or prediction["label"] != reference["label"]
        ):
            raise ValueError(
                "container prediction or deployment differs from the flagship run"
            )
        np.testing.assert_allclose(
            prediction["probabilities"], reference["probabilities"], atol=2e-5
        )
        with urlopen(base + "/ready", timeout=10) as response:
            after = json.load(response)
        if ready["processed"] != 0 or after["processed"] != 1 or after["errors"]:
            raise ValueError("service traffic counts disagree with the single request")
        digest_script = (
            "import hashlib,json,p3.sdk; from pathlib import Path; "
            "print(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() "
            "for p in Path(p3.sdk.__file__).parent.iterdir() if p.suffix in ('.py','.cu','.html')}))"
        )
        image_files = json.loads(
            command("exec", container, "python", "-c", digest_script)
        )
        expected_files = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root / "p3").iterdir()
            if p.suffix in (".py", ".cu", ".html")
        }
        if image_files != expected_files:
            raise ValueError("running container package differs from the checkout")
        report = {
            "image_id": command(
                "container", "inspect", container, "--format", "{{.Image}}"
            ),
            "image_tag": image,
            "sdk_sha256": image_files["sdk.py"],
            "package_files_sha256": image_files,
            "clip_id": expected["source"]["clip_id"],
            "ready": ready,
            "prediction": prediction,
        }
        report["checkout_source_mounted"] = args.mount_source
        output = root / (
            "work/container-dev.json"
            if args.mount_source
            else "reports/deployment/container.json"
        )
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        subprocess.run(
            ["docker", "stop", container], check=True, stdout=subprocess.DEVNULL
        )


if __name__ == "__main__":
    main()
