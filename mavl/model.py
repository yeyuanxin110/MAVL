"""Visual encoder used by the MAVL retrieval interface."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_DINOV3_REPOSITORY = "facebookresearch/dinov3"
BACKBONE_NAME = "dinov3_vitb16"


def _load_checkpoint(path: str | Path) -> Mapping[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise TypeError("The checkpoint must contain a state-dict mapping.")
    return payload


def _unwrap_state_dict(payload: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    state: Any = payload
    for key in ("model", "state_dict", "backbone"):
        if isinstance(state, Mapping) and key in state and isinstance(state[key], Mapping):
            state = state[key]
            break
    if not isinstance(state, Mapping):
        raise TypeError("Unable to locate a model state dict in the checkpoint.")
    return state


def _extract_dinov3_state(payload: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    state = _unwrap_state_dict(payload)
    cleaned: dict[str, torch.Tensor] = {}
    prefixes = (
        "module.backbone.dinov3.",
        "backbone.dinov3.",
        "module.dinov3.",
        "dinov3.",
    )
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        for prefix in prefixes:
            if name.startswith(prefix):
                cleaned[name[len(prefix) :]] = value
                break
    if cleaned:
        return cleaned

    # Also accept an inference checkpoint containing the official DINOv3 keys.
    direct = {
        name.removeprefix("module."): value
        for name, value in state.items()
        if isinstance(value, torch.Tensor)
    }
    if "patch_embed.proj.weight" not in direct:
        raise KeyError(
            "No DINOv3 visual-backbone weights were found. Expected keys beginning "
            "with 'backbone.dinov3.' or an official DINOv3 state dict."
        )
    return direct


def _build_dinov3(repository: str | Path | None) -> nn.Module:
    repository = repository or os.environ.get("DINOV3_REPO", DEFAULT_DINOV3_REPOSITORY)
    local_path = Path(str(repository)).expanduser()
    if local_path.exists():
        return torch.hub.load(
            str(local_path.resolve()),
            BACKBONE_NAME,
            source="local",
            pretrained=False,
        )
    return torch.hub.load(
        str(repository),
        BACKBONE_NAME,
        source="github",
        pretrained=False,
        trust_repo=True,
    )


def _valid_mask_pool(tokens: torch.Tensor, raw_images: torch.Tensor, patch_size: int) -> torch.Tensor:
    pixel_valid = (raw_images.abs().sum(dim=1, keepdim=True) > 1e-6).float()
    patch_valid = F.avg_pool2d(pixel_valid, kernel_size=patch_size, stride=patch_size).flatten(1)
    weights = patch_valid / (patch_valid.sum(dim=1, keepdim=True) + 1e-6)
    descriptors = (tokens * weights.unsqueeze(-1)).sum(dim=1)
    return F.normalize(descriptors, dim=-1)


class MAVLEncoder(nn.Module):
    """Shared DINOv3-B/16 encoder with MAVL valid-mask pooling."""

    def __init__(self, backbone: nn.Module, use_valid_mask: bool = True):
        super().__init__()
        self.backbone = backbone
        self.use_valid_mask = bool(use_valid_mask)
        patch_size = getattr(backbone, "patch_size", 16)
        if isinstance(patch_size, (tuple, list)):
            patch_size = patch_size[0]
        self.patch_size = int(patch_size)
        self.embed_dim = int(getattr(backbone, "embed_dim", 768))

    def forward(self, images: torch.Tensor, raw_images: torch.Tensor | None = None) -> torch.Tensor:
        features = self.backbone.forward_features(images)
        tokens = features["x_norm_patchtokens"]
        if self.use_valid_mask and raw_images is not None:
            return _valid_mask_pool(tokens, raw_images, self.patch_size)
        return F.normalize(tokens.mean(dim=1), dim=-1)


def load_encoder(
    checkpoint: str | Path,
    device: torch.device | str,
    dinov3_repository: str | Path | None = None,
    use_valid_mask: bool = True,
) -> MAVLEncoder:
    """Build the official DINOv3-B/16 architecture and load MAVL visual weights."""

    payload = _load_checkpoint(checkpoint)
    state = _extract_dinov3_state(payload)
    backbone = _build_dinov3(dinov3_repository)
    missing, unexpected = backbone.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint/backbone mismatch. "
            f"Missing keys: {missing[:8]}; unexpected keys: {unexpected[:8]}"
        )
    encoder = MAVLEncoder(backbone, use_valid_mask=use_valid_mask)
    encoder.to(device).eval()
    return encoder
