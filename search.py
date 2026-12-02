"""Retrieve the Top-K gallery images for one query or a directory of queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mavl.model import load_encoder
from mavl.retrieval import extract_paths, load_gallery_index, resolve_device, topk_cosine
from mavl.transforms import list_images
from mavl.visualization import save_topk_visualization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="MAVL checkpoint path")
    parser.add_argument("--index", required=True, help="Gallery .npz index")
    parser.add_argument("--query", required=True, help="Query image or directory")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="outputs/results.json", help="Output JSON")
    parser.add_argument("--gallery-root", default=None, help="Override the gallery root saved in the index")
    parser.add_argument("--visualize", default=None, help="Optional output image; requires a single query")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--dinov3-repo",
        default=None,
        help="Optional local DINOv3 repository. The official GitHub repository is used by default.",
    )
    parser.add_argument("--disable-valid-mask", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index = load_gallery_index(args.index)
    device = resolve_device(args.device)
    queries = list_images(args.query)
    if args.visualize and len(queries) != 1:
        raise ValueError("--visualize can be used only with a single query image.")

    gallery_root = Path(args.gallery_root or index.gallery_root).expanduser().resolve()
    gallery_paths = [gallery_root / relative for relative in index.paths.tolist()]
    missing = [path for path in gallery_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} gallery images are unavailable. "
            "Use --gallery-root if the gallery was moved."
        )

    print(f"[queries] {len(queries)}")
    print(f"[gallery] {len(gallery_paths)}")
    print(f"[device]  {device}")
    encoder = load_encoder(
        args.weights,
        device=device,
        dinov3_repository=args.dinov3_repo,
        use_valid_mask=not args.disable_valid_mask,
    )
    query_features = extract_paths(
        encoder,
        queries,
        device=device,
        input_size=index.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        description="Encoding queries",
    )
    indices, scores = topk_cosine(query_features, index.features, args.top_k)

    records = []
    for row, query in enumerate(queries):
        results = []
        for rank, (gallery_index, score) in enumerate(zip(indices[row], scores[row]), start=1):
            relative_path = str(index.paths[int(gallery_index)])
            results.append(
                {
                    "rank": rank,
                    "path": relative_path,
                    "similarity": round(float(score), 6),
                }
            )
        records.append({"query": str(query), "results": results})

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"queries": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved]   {output}")

    if args.visualize:
        visual_results = [
            (gallery_paths[int(gallery_index)], float(score))
            for gallery_index, score in zip(indices[0], scores[0])
        ]
        visual_path = save_topk_visualization(queries[0], visual_results, args.visualize)
        print(f"[visual]  {visual_path}")

    for record in records:
        print(f"\nQuery: {record['query']}")
        for result in record["results"]:
            print(f"  {result['rank']:>2}. {result['similarity']:.6f}  {result['path']}")


if __name__ == "__main__":
    main()
