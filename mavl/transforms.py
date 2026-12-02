"""Image loading and deterministic MAVL inference preprocessing."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def load_image(path: str | Path, input_size: int = 384) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized input and the resized [0, 1] tensor used for valid-mask pooling."""

    path = Path(path)
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        raw = TF.pil_to_tensor(image).float().div_(255.0)
    raw = TF.resize(
        raw,
        [input_size, input_size],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    normalized = TF.normalize(raw, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return normalized, raw


def list_images(path: str | Path) -> list[Path]:
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {path.suffix}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Image path not found: {path}")
    images = sorted(
        file for file in path.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images found under: {path}")
    return images
