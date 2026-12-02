"""Datasets used by the public inference scripts."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from .transforms import load_image


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], input_size: int = 384):
        self.paths = [Path(path) for path in paths]
        self.input_size = int(input_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        normalized, raw = load_image(self.paths[index], input_size=self.input_size)
        return normalized, raw, str(self.paths[index])
