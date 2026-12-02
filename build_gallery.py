"""Build a reusable MAVL descriptor index for a reference-image gallery."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mavl.model import load_encoder
from mavl.retrieval import GalleryIndex, extract_paths, resolve_device, save_gallery_index
from mavl.transforms import list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="MAVL checkpoint path")
    parser.add_argument("--images", required=True, help="Gallery image directory")
    parser.add_argument("--output", default="outputs/gallery.npz", help="Output .npz index")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument(
        "--dinov3-repo",
        default=None,
        help="Optional local DINOv3 repository. The official GitHub repository is used by default.",
    )
    parser.add_argument("--disable-valid-mask", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    gallery_root = Path(args.images).expanduser().resolve()
    paths = list_images(gallery_root)
    print(f"[gallery] {len(paths)} images")
    print(f"[device]  {device}")

    encoder = load_encoder(
        args.weights,
        device=device,
        dinov3_repository=args.dinov3_repo,
        use_valid_mask=not args.disable_valid_mask,
    )
    features = extract_paths(
        encoder,
        paths,
        device=device,
        input_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        description="Building gallery",
    )
    relative_paths = np.asarray(
        [path.relative_to(gallery_root).as_posix() for path in paths], dtype=np.str_
    )
    index = GalleryIndex(
        features=features,
        paths=relative_paths,
        gallery_root=str(gallery_root),
        input_size=args.input_size,
    )
    output = save_gallery_index(index, args.output)
    print(f"[saved]   {output}")
    print(f"[shape]   {features.shape}")


if __name__ == "__main__":
    main()
