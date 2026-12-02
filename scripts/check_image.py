"""Boot the GPU image, predict a real flagship clip over HTTP, then stop the container."""

import argparse
import hashlib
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
    parser.add_argument("--mount-source", action="store_true", help="test checkout changes against image dependencies")
    args = parser.parse_args()
    root = Path.cwd()
    expected = json.loads((root / "reports/deployment/flagship.json").read_text())
    image = "p3-perception:kth-v1"
    mounts = ["--mount", f"type=bind,source={root / 'p3'},target=/opt/p3/p3,readonly"] if args.mount_source else []
    container = command("run", "-d", "--rm", "--gpus", "all", "-p", "127.0.0.1::8781", *mounts, image)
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
                time.sleep(.5)
        pixels = np.load(root / expected["source"]["frames_path"], allow_pickle=False)
        request = Request(base + "/predict", data=pixels.tobytes(), headers={"Content-Type": "application/octet-stream"})
        with urlopen(request, timeout=10) as response:
            prediction = json.load(response)
        reference = expected["updated_prediction"]
        if (ready["model_version"] != reference["model_version"] or
                prediction["model_version"] != reference["model_version"] or prediction["label"] != reference["label"]):
            raise ValueError("container prediction or deployment differs from the flagship run")
        np.testing.assert_allclose(prediction["probabilities"], reference["probabilities"], atol=2e-5)
        digest_script = "import hashlib,p3.sdk; print(hashlib.sha256(open(p3.sdk.__file__,'rb').read()).hexdigest())"
        image_source = command("exec", container, "python", "-c", digest_script)
        if image_source != hashlib.sha256((root / "p3/sdk.py").read_bytes()).hexdigest():
            raise ValueError("running container SDK differs from the checkout")
        report = {"image_id": command("container","inspect",container,"--format","{{.Image}}"), "image_tag":image,
                  "sdk_sha256": image_source, "clip_id":expected["source"]["clip_id"], "ready":ready, "prediction":prediction}
        report["checkout_source_mounted"] = args.mount_source
        output = root / ("work/container-dev.json" if args.mount_source else "reports/deployment/container.json")
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        subprocess.run(["docker","stop",container],check=True,stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
