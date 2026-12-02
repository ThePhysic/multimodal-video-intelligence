"""Small temporal action classifier shared by training, export and deployment."""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn

CLASSES = ("handclapping", "handwaving", "walking")
ARCHITECTURE = "temporal-cnn-v1"
SAMPLE_SHAPE = (8, 64, 64, 3)


def preprocess(rgb: torch.Tensor) -> torch.Tensor:
    if (
        rgb.dtype != torch.uint8
        or rgb.ndim != 5
        or tuple(rgb.shape[1:]) != SAMPLE_SHAPE
    ):
        raise ValueError(
            f"expected uint8 batch [N,{SAMPLE_SHAPE}], received {rgb.shape} {rgb.dtype}"
        )
    return rgb.float().sum(dim=-1).div_(765.0)


def read_clip(path: Path, *, expected_sha256: str | None = None) -> torch.Tensor:
    source = path
    if expected_sha256 is not None:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"clip content changed: {path}")
        source = io.BytesIO(content)
    pixels = np.load(source, allow_pickle=False)
    if pixels.dtype != np.uint8 or pixels.shape != SAMPLE_SHAPE:
        raise ValueError(f"{path}: expected {SAMPLE_SHAPE} RGB uint8")
    return torch.from_numpy(pixels)


class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(8, 24, 5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.AvgPool2d(4),
            nn.Flatten(),
        )
        self.head = nn.Linear(192, len(CLASSES))

    def encode(self, clips):
        # Retain scene appearance alongside signed motion between ordered samples.
        signal = torch.cat((clips[:, :1], 4.0 * (clips[:, 1:] - clips[:, :-1])), dim=1)
        return self.features(signal)

    def forward(self, clips):
        return self.head(self.encode(clips))


def load_model(path: Path, device="cpu") -> TemporalCNN:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if (
        checkpoint["architecture"] != ARCHITECTURE
        or tuple(checkpoint["classes"]) != CLASSES
    ):
        raise ValueError("incompatible perception checkpoint")
    model = TemporalCNN()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
