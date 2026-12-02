"""Frozen contrastive image/text encoders and a trained temporal residual adapter."""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPModel, PreTrainedTokenizerFast

from .artifacts import digest, file_digest


# Git blob IDs for metadata and LFS SHA-256 for weights at the released revisions.
_RELEASE_FILES = {
    "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268": (
        "a2a88b96561196777ca173b15309ea859f4d2ce0",
        "pytorch_model.bin",
        "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    ),
    "a2a8c6eaa2549ad66eb7c31b85022bf58273a26c": (
        "5df1711dff244027dd3976604c406b138e1e9fcd",
        "model.safetensors",
        "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc",
    ),
}


def bundle_digest(directory, spec):
    weight = spec["weight"]
    if weight not in {"pytorch_model.bin", "model.safetensors"}:
        raise ValueError(f"unsupported CLIP weight file: {weight}")
    blobs = {}
    for name in ("config.json", "preprocessor_config.json", "tokenizer.json"):
        data = (directory / name).read_bytes()
        blobs[name] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    blobs[weight] = file_digest(directory / weight)
    if spec["revision"] in _RELEASE_FILES:
        config, filename, weights = _RELEASE_FILES[spec["revision"]]
        expected = {
            "config.json": config,
            "preprocessor_config.json": "5a12a1eb250987a4eee0e3e7d7338c4b22724be1",
            "tokenizer.json": "564c0ebd5ce29c4ee4864004aee693deadd3128c",
            filename: weights,
        }
        if blobs != expected:
            raise ValueError("local encoder files differ from the pinned model release")
    return digest(blobs)


class Encoder:
    def __init__(self, model_dir, device, spec=None, *, expected_digest=None):
        import json

        directory = Path(model_dir)
        if spec is None:
            weight = (
                "model.safetensors"
                if (directory / "model.safetensors").is_file()
                else "pytorch_model.bin"
            )
            spec = {"revision": directory.name, "weight": weight}
        self.bundle_digest = bundle_digest(directory, spec)
        if expected_digest is not None and self.bundle_digest != expected_digest:
            raise ValueError("encoder files differ from the indexed model")
        self.device = torch.device(device)
        self.model = (
            CLIPModel.from_pretrained(
                directory,
                local_files_only=True,
                use_safetensors=spec["weight"] == "model.safetensors",
            )
            .eval()
            .to(device)
        )
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(directory / "tokenizer.json"), pad_token="<|endoftext|>"
        )
        pre = json.loads((directory / "preprocessor_config.json").read_text())
        self.side = self.model.config.vision_config.image_size
        self.mean = torch.tensor(pre["image_mean"], device=device)[None, :, None, None]
        self.std = torch.tensor(pre["image_std"], device=device)[None, :, None, None]

    @torch.inference_mode()
    def text(self, prompts):
        ids = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
        )
        out = self.model.get_text_features(
            input_ids=ids.input_ids.to(self.device),
            attention_mask=ids.attention_mask.to(self.device),
        )
        return F.normalize(out.float(), dim=-1)

    @torch.inference_mode()
    def frames(self, clips):
        if clips.ndim != 5 or clips.shape[-1] != 3 or clips.dtype != torch.uint8:
            raise ValueError("expected uint8 RGB (batch,time,height,width,3)")
        n, t = clips.shape[:2]
        x = clips.flatten(0, 1).permute(0, 3, 1, 2).to(self.device, torch.float32) / 255
        # Each corpus frame is already square. Bicubic interpolation can overshoot.
        x = F.interpolate(
            x,
            size=(self.side, self.side),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp_(0, 1)
        out = self.model.get_image_features(pixel_values=(x - self.mean) / self.std)
        return F.normalize(out.float(), dim=-1).reshape(n, t, -1)

    def scale(self):
        return float(self.model.logit_scale.detach().exp().clamp(max=100).cpu())


class TemporalAdapter(nn.Module):
    """Low-rank residual in the encoder's text-aligned visual projection space."""

    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(3 * width, rank)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, frames):
        mean = frames.mean(1)
        # Signed change and inter-frame absolute change retain motion information.
        delta = frames[:, 1:] - frames[:, :-1]
        feature = torch.cat(
            (mean, delta.abs().mean(1), frames[:, -1] - frames[:, 0]), -1
        )
        return F.normalize(mean + self.up(F.gelu(self.down(feature))), dim=-1)


def train_adapter(frames, prompts, classes, cfg, *, scale, soft_targets=None):
    torch.manual_seed(cfg["seed"])
    adapter = TemporalAdapter(frames.shape[-1], cfg["adapter_rank"])
    optim = torch.optim.AdamW(adapter.parameters(), lr=cfg["learning_rate"])
    steps = cfg["teacher_steps"] if soft_targets is None else cfg["student_steps"]
    for _ in range(steps):
        proj = adapter(frames)
        logits = [scale * proj @ p.T for p in prompts]
        if soft_targets is None:
            loss = sum(
                F.cross_entropy(v, target)
                for v, target in zip(logits, classes, strict=True)
            )
        else:
            temp = cfg["temperature"]
            loss = (
                sum(
                    F.kl_div(F.log_softmax(v / temp, -1), prob, reduction="batchmean")
                    for v, prob in zip(logits, soft_targets, strict=True)
                )
                * temp**2
            )
        optim.zero_grad()
        loss.backward()
        optim.step()
    return adapter.eval()


def checked_clips(path, expected_sha256=None):
    if expected_sha256 is not None:
        content = Path(path).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"input frame digest differs for {path}")
        path = io.BytesIO(content)
    clips = np.load(path, allow_pickle=False)
    if clips.shape != (8, 64, 64, 3) or clips.dtype != np.uint8:
        raise ValueError(f"invalid RGB frame tensor {path}")
    return clips


class Annotator:
    """Run the published teacher or distilled student over additional RGB clips."""

    def __init__(
        self, index_dir=Path("work/vision/index"), *, role="teacher", device="cpu"
    ):
        from .vision import SearchIndex

        if role not in ("teacher", "student"):
            raise ValueError("expected teacher or student")
        index = SearchIndex(index_dir, device=device)
        meta = index.meta
        self.version = index.directory.name
        self.frames_digest = meta["frames_sha256"]
        self.role = role
        self.taxonomy = meta["taxonomy_version"]
        self.encoder = Encoder(
            index.root.parent / "models" / role / meta[role]["revision"],
            device,
            meta[role],
            expected_digest=meta.get("encoder_digests", {}).get(role),
        )
        self.adapter = TemporalAdapter(
            self.encoder.model.config.projection_dim, meta["adapter_rank"]
        )
        weights = index.directory / f"{role}-adapter.pt"
        if file_digest(weights) != meta[f"{role}_adapter_sha256"]:
            raise ValueError("adapter digest mismatch")
        self.adapter.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        self.adapter.eval()
        self.labels = meta["label_order"]
        self.prompts = {
            domain: self.encoder.text([meta["taxonomy"][domain][k] for k in keys]).cpu()
            for domain, keys in self.labels.items()
        }

    @torch.inference_mode()
    def predict(self, clips):
        frames = torch.as_tensor(clips)
        if frames.ndim != 5 or frames.shape[1:] != (8, 64, 64, 3):
            raise ValueError("expected a batch of 8 x 64 x 64 RGB clips")
        features = self.adapter(self.encoder.frames(frames).cpu())
        result = [
            dict(
                annotation_version=self.version,
                annotation_model=self.role,
                taxonomy_version=self.taxonomy,
                evidence_kind="model_estimate",
            )
            for _ in clips
        ]
        for domain, prompt in self.prompts.items():
            scores = (self.encoder.scale() * features @ prompt.T).softmax(-1)
            for row, probabilities in zip(result, scores, strict=True):
                row[f"predicted_{domain}"] = self.labels[domain][
                    probabilities.argmax().item()
                ]
                row[f"{domain}_confidence"] = probabilities.max().item()
        return result
