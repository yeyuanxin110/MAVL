"""Run a fixed, bidirectional MAVL retrieval benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms.v2 import functional as TFV2
from tqdm import tqdm

from .model import load_encoder
from .retrieval import resolve_device
from .transforms import IMAGENET_MEAN, IMAGENET_STD


ROOT = Path(__file__).resolve().parents[1]
INPUT_SIZE = (384, 384)
K_VALUES = (1, 5, 10)


class BenchmarkImages(Dataset):
    def __init__(self, root: Path, records: list[dict], infrared: bool):
        self.root = root
        self.records = records
        self.infrared = infrared

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.root / self.records[index]["path"]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if self.infrared:
                raw = TF.to_tensor(TF.resize(rgb, INPUT_SIZE, antialias=True))
            else:
                raw = TFV2.to_dtype(TFV2.to_image(rgb), dtype=torch.float32, scale=True)
                raw = TFV2.resize(raw, INPUT_SIZE, antialias=True)
        return TF.normalize(raw, IMAGENET_MEAN, IMAGENET_STD), raw


@torch.inference_mode()
def extract_features(
    encoder, loader: DataLoader, device: torch.device, flip: bool, title: str
) -> torch.Tensor:
    features = []
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for images, raw in tqdm(loader, desc=title, unit="batch"):
        images = images.to(device, non_blocking=True)
        raw = raw.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            embedding = encoder(images, raw)
            if flip:
                mirrored = encoder(images.flip((-1,)), raw.flip((-1,)))
                embedding = F.normalize(embedding.float(), dim=-1)
                mirrored = F.normalize(mirrored.float(), dim=-1)
                merged = (embedding + mirrored) * 0.5
                embedding = F.normalize(merged, dim=-1)
        features.append(embedding.float().cpu())
    return torch.cat(features)


def crossgeo_metrics(
    query: torch.Tensor,
    gallery: torch.Tensor,
    queries: list[dict],
    gallery_items: list[dict],
    infrared: bool,
) -> dict[str, float]:
    q = query.numpy()
    g = gallery.numpy()
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    if infrared:
        # The infrared evaluator renormalizes before passing the features to the ranker.
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
    order = np.argsort(-(q @ g.T), axis=1)

    coordinate_type = np.int64 if infrared else np.float64
    q_positions = np.asarray([item["position"] for item in queries], dtype=coordinate_type)
    g_positions = np.asarray([item["position"] for item in gallery_items], dtype=coordinate_type)
    distances = np.linalg.norm(q_positions[:, None, :] - g_positions[None, :, :], axis=2)
    if infrared:
        matches = distances <= 96.0
    else:
        query_ids = np.asarray([item["anchor"] for item in queries])
        gallery_ids = np.asarray([item["anchor"] for item in gallery_items])
        matches = query_ids[:, None] == gallery_ids[None, :]

    ranked_matches = np.take_along_axis(matches, order, axis=1)
    ranks = np.arange(1, len(gallery_items) + 1)
    positives = np.count_nonzero(matches, axis=1)
    precision = np.cumsum(ranked_matches, axis=1) / ranks
    ap = (precision * ranked_matches).sum(axis=1) / np.maximum(1, positives)
    metrics = {
        f"R@{k}": float(ranked_matches[:, :k].any(axis=1).mean() * 100)
        for k in K_VALUES
    }
    metrics["AP"] = float(ap.mean() * 100)

    distance_at_top = np.take_along_axis(distances, order[:, :max(K_VALUES)], axis=1)
    tile_width = 192.0 if infrared else 2048.0
    logits = np.clip(6.0 * (distance_at_top / tile_width - 0.75), -60.0, 60.0)
    proximity = 1.0 / (1.0 + np.exp(logits))
    for k in K_VALUES:
        rank_weights = np.arange(k, 0, -1, dtype=np.float64)
        weighted = np.average(proximity[:, :k], axis=1, weights=rank_weights)
        metrics[f"PDM@{k}"] = float(weighted.mean() * 100)
    return metrics


@torch.inference_mode()
def university_metrics(
    query: torch.Tensor,
    gallery: torch.Tensor,
    queries: list[dict],
    gallery_items: list[dict],
    hubness: tuple[int, float],
    device: torch.device,
) -> dict[str, float]:
    q = F.normalize(query.to(device), dim=-1)
    g = F.normalize(gallery.to(device), dim=-1)
    scores = q @ g.T
    k, penalty = hubness
    scores -= penalty * scores.topk(k, dim=0).values.mean(dim=0)

    anchors = sorted({item["anchor"] for item in queries + gallery_items})
    labels = {anchor: index for index, anchor in enumerate(anchors)}
    query_ids = torch.tensor([labels[item["anchor"]] for item in queries], device=device)
    gallery_ids = torch.tensor([labels[item["anchor"]] for item in gallery_items], device=device)
    positives = (query_ids[:, None] == gallery_ids[None, :]).sum(dim=1)
    valid = positives > 0
    if not valid.any():
        raise ValueError("No University-1652 query has a matching gallery location.")
    ranking = torch.argsort(scores[valid], dim=1, descending=True)
    matches = gallery_ids[ranking].eq(query_ids[valid, None])
    ranks = torch.arange(1, g.shape[0] + 1, dtype=torch.float32, device=device)
    precision = matches.float().cumsum(dim=1) / ranks
    average_precision = (precision * matches).sum(dim=1) / positives[valid].float()
    return {
        "R@1": matches[:, 0].float().mean().item() * 100,
        "AP": average_precision.mean().item() * 100,
    }


def university_items(data_root: Path, role: str) -> list[dict]:
    base = data_root / "test" / role
    if not base.is_dir():
        raise FileNotFoundError(f"Missing University-1652 folder: {base}")
    return [
        {"path": path.relative_to(data_root).as_posix(), "anchor": folder.name}
        for folder in sorted(base.iterdir()) if folder.is_dir()
        for path in sorted(folder.iterdir()) if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]


def read_splits(data_root: Path, dataset: str, university: bool) -> dict:
    path = data_root / "manifest.json"
    if university and not path.is_file():
        return {
            "forward": {
                "query": university_items(data_root, "query_drone"),
                "gallery": university_items(data_root, "gallery_satellite"),
            },
            "reverse": {
                "query": university_items(data_root, "query_satellite"),
                "gallery": university_items(data_root, "gallery_drone"),
            },
        }
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See the benchmark download instructions in the README.")
    splits = json.loads(path.read_text(encoding="utf-8"))
    if splits["dataset"] != dataset:
        raise ValueError(f"Expected {dataset} data, found {splits['dataset']} in {path}.")
    return splits


def run_benchmark(
    dataset: str, weight: str, query_count: int, gallery_count: int, batch_size: int
) -> None:
    university = dataset == "university1652"
    infrared = dataset == "crossgeo-ir"
    parser = argparse.ArgumentParser(description=f"Run MAVL inference on {dataset}.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / dataset)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / weight)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / f"{dataset}.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dinov3-repo")
    args = parser.parse_args()

    splits = read_splits(args.data, dataset, university)
    expected = {"forward": (query_count, gallery_count), "reverse": (gallery_count, query_count)}
    if university:
        expected["reverse"] = (701, 51355)
    for direction, counts in expected.items():
        actual = tuple(len(splits[direction][role]) for role in ("query", "gallery"))
        if actual != counts:
            raise ValueError(f"{dataset} {direction}: expected {counts} query/gallery images, found {actual}.")

    device = resolve_device(args.device)
    encoder = load_encoder(args.weights, device, args.dinov3_repo, use_valid_mask=not infrared)
    print(f"{dataset} on {device}", flush=True)

    stored = {}
    outputs = {}
    modality = "drone" if university else "infrared" if infrared else "sar"
    reference = "satellite" if university else "optical"
    directions = {"forward": f"{modality}_to_{reference}", "reverse": f"{reference}_to_{modality}"}
    hubness = {"forward": (100, 0.6), "reverse": (2, 0.75)}
    for direction, label in directions.items():
        split = splits[direction]
        features = {}
        for role in ("query", "gallery"):
            records = split[role]
            keys = tuple(record["path"] for record in records)
            if keys not in stored:
                loader = DataLoader(
                    BenchmarkImages(args.data, records, infrared),
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    pin_memory=device.type == "cuda",
                )
                stored[keys] = extract_features(encoder, loader, device, university, f"{label} {role}")
            features[role] = stored[keys]
        query, gallery = features["query"], features["gallery"]
        if university:
            metrics = university_metrics(query, gallery, split["query"], split["gallery"], hubness[direction], device)
        else:
            metrics = crossgeo_metrics(query, gallery, split["query"], split["gallery"], infrared)
        outputs[label] = metrics
        formatted = "  ".join(f"{name}={value:.2f}" for name, value in metrics.items())
        print(f"{label}: {formatted}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")
