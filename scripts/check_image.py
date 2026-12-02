"""Boot the GPU image, predict a real flagship clip over HTTP, then stop the container."""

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
    root = Path.cwd()
    expected = json.loads((root / "reports/deployment/flagship.json").read_text())
    image = "p3-perception:kth-v1"
    container = command("run", "-d", "--rm", "--gpus", "all", "-p", "127.0.0.1::8781", image)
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
        report = {"image_id": command("image","inspect",image,"--format","{{.Id}}"),
                  "clip_id":expected["source"]["clip_id"], "ready":ready, "prediction":prediction}
        (root / "reports/deployment/container.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        subprocess.run(["docker","stop",container],check=True,stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
