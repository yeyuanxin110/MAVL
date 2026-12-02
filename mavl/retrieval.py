"""Feature extraction and cosine-retrieval helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ImagePathDataset


@dataclass
class GalleryIndex:
    features: np.ndarray
    paths: np.ndarray
    gallery_root: str
    input_size: int

    def validate(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("Gallery features must have shape [N, D].")
        if len(self.features) != len(self.paths):
            raise ValueError("Gallery feature and path counts differ.")
        if len(self.features) == 0:
            raise ValueError("The gallery index is empty.")


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but CUDA is unavailable.")
    return device


@torch.inference_mode()
def extract_paths(
    encoder: torch.nn.Module,
    paths: list[Path],
    device: torch.device,
    input_size: int = 384,
    batch_size: int = 32,
    num_workers: int = 4,
    description: str = "Extracting features",
) -> np.ndarray:
    dataset = ImagePathDataset(paths, input_size=input_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    features: list[np.ndarray] = []
    for images, raw_images, _ in tqdm(loader, desc=description, unit="batch"):
        images = images.to(device, non_blocking=True)
        raw_images = raw_images.to(device, non_blocking=True)
        descriptors = encoder(images, raw_images=raw_images)
        features.append(descriptors.float().cpu().numpy())
    return np.concatenate(features, axis=0)


def extract_directory(*args, **kwargs) -> np.ndarray:
    """Backward-compatible alias for feature extraction."""

    return extract_paths(*args, **kwargs)


def save_gallery_index(index: GalleryIndex, output: str | Path) -> Path:
    index.validate()
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=index.features.astype(np.float32, copy=False),
        paths=index.paths.astype(np.str_),
        gallery_root=np.asarray(index.gallery_root),
        input_size=np.asarray(index.input_size, dtype=np.int32),
    )
    return output


def load_gallery_index(path: str | Path) -> GalleryIndex:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Gallery index not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        index = GalleryIndex(
            features=np.asarray(data["features"], dtype=np.float32),
            paths=np.asarray(data["paths"], dtype=np.str_),
            gallery_root=str(data["gallery_root"].item()),
            input_size=int(data["input_size"].item()),
        )
    index.validate()
    return index


def topk_cosine(query_features: np.ndarray, gallery_features: np.ndarray, top_k: int):
    if query_features.ndim != 2 or gallery_features.ndim != 2:
        raise ValueError("Query and gallery features must be matrices.")
    if query_features.shape[1] != gallery_features.shape[1]:
        raise ValueError("Query and gallery descriptor dimensions differ.")
    top_k = min(max(int(top_k), 1), len(gallery_features))
    similarities = query_features @ gallery_features.T
    indices = np.argsort(-similarities, axis=1)[:, :top_k]
    scores = np.take_along_axis(similarities, indices, axis=1)
    return indices, scores
