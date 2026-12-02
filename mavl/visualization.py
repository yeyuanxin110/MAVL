"""Small contact-sheet visualization for retrieval results."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _thumbnail(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), "white")
        x = (size - image.width) // 2
        y = (size - image.height) // 2
        canvas.paste(image, (x, y))
        return canvas


def save_topk_visualization(
    query: Path,
    results: list[tuple[Path, float]],
    output: str | Path,
    tile_size: int = 220,
) -> Path:
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    margin, label_height = 16, 42
    columns = 1 + len(results)
    width = margin * (columns + 1) + tile_size * columns
    height = margin * 2 + tile_size + label_height
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    items = [("Query", query, None)] + [
        (f"Rank {rank}", path, score) for rank, (path, score) in enumerate(results, start=1)
    ]
    for column, (title, path, score) in enumerate(items):
        x = margin + column * (tile_size + margin)
        canvas.paste(_thumbnail(path, tile_size), (x, margin))
        label = title if score is None else f"{title}  score={score:.4f}"
        draw.text((x, margin + tile_size + 8), label, fill="black", font=font)
        draw.text((x, margin + tile_size + 23), path.name[:32], fill="#444444", font=font)
    canvas.save(output, quality=95)
    return output
