"""Dataset statistics, charts and a preview grid.

Charts (counts, box sizes) contain no dataset pixels and go to docs/images/ (committed).
The preview grid shows NEU-DET images, so it is written as preview_*.png, which is gitignored.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.data.split import SPLIT_NAMES
from edge_inspect.data.validate import Sample

BACKGROUND = "(background)"
_COLORS = ("#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4")


@dataclass
class DatasetStats:
    # split -> class name -> count
    images: dict[str, dict[str, int]] = field(default_factory=dict)
    instances: dict[str, dict[str, int]] = field(default_factory=dict)
    # box sizes in pixels (all splits)
    box_widths: list[float] = field(default_factory=list)
    box_heights: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"images": self.images, "instances": self.instances, "n_boxes": len(self.box_widths)}


def compute_stats(samples: Sequence[Sample], splits: Mapping[str, list[str]]) -> DatasetStats:
    labels = [*CLASS_NAMES, BACKGROUND]
    stats = DatasetStats(
        images={s: dict.fromkeys(labels, 0) for s in SPLIT_NAMES},
        instances={s: dict.fromkeys(CLASS_NAMES, 0) for s in SPLIT_NAMES},
    )
    split_of = {name: split for split, names in splits.items() for name in names}
    for sample in samples:
        split = split_of[sample.name]
        primary = sample.primary_class
        stats.images[split][BACKGROUND if primary is None else CLASS_NAMES[primary]] += 1
        for a in sample.objects:
            stats.instances[split][CLASS_NAMES[a.class_id]] += 1
            stats.box_widths.append(a.box.xmax - a.box.xmin)
            stats.box_heights.append(a.box.ymax - a.box.ymin)
    return stats


def format_table(stats: DatasetStats) -> str:
    """Plain-text table: images / instances per class and split."""
    header = f"{'class':<18}" + "".join(f"{s:>14}" for s in SPLIT_NAMES) + f"{'total':>14}"
    lines = ["images / instances per class", header, "-" * len(header)]
    for name in [*CLASS_NAMES, BACKGROUND]:
        imgs = [stats.images[s][name] for s in SPLIT_NAMES]
        inst = [stats.instances[s].get(name, 0) for s in SPLIT_NAMES]
        if name == BACKGROUND and not any(imgs):
            continue
        cells = "".join(f"{f'{i} / {n}':>14}" for i, n in zip(imgs, inst, strict=True))
        lines.append(f"{name:<18}{cells}{f'{sum(imgs)} / {sum(inst)}':>14}")
    return "\n".join(lines)


def plot_class_counts(stats: DatasetStats, path: Path) -> None:
    """Stacked bars (by split) of images and instances per class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, key, title in ((axes[0], "images", "Images"), (axes[1], "instances", "Instances")):
        table: dict[str, dict[str, int]] = getattr(stats, key)
        bottom = [0] * len(CLASS_NAMES)
        for split in SPLIT_NAMES:
            values = [table[split][c] for c in CLASS_NAMES]
            ax.bar(CLASS_NAMES, values, bottom=bottom, label=split)
            bottom = [b + v for b, v in zip(bottom, values, strict=True)]
        ax.set_title(f"{title} per class (NEU-DET)")
        ax.tick_params(axis="x", rotation=30)
        ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_box_sizes(stats: DatasetStats, path: Path) -> None:
    """Histogram of box widths and heights in pixels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    upper = max([*stats.box_widths, *stats.box_heights, 1.0])
    bins = [i * upper / 20 for i in range(21)]
    ax.hist(stats.box_widths, bins=bins, histtype="step", linewidth=2, label="width")
    ax.hist(stats.box_heights, bins=bins, histtype="step", linewidth=2, label="height")
    ax.set_xlabel("box size [px]")
    ax.set_ylabel("boxes")
    ax.set_title(f"Box sizes (NEU-DET, {len(stats.box_widths)} boxes)")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def preview_grid(
    samples: Sequence[Sample], path: Path, per_class: int = 4, tile: int = 200
) -> None:
    """Grid with one row per class (first `per_class` images by name) and boxes drawn."""
    rows = [
        sorted((s for s in samples if s.primary_class == cid), key=lambda s: s.name)[:per_class]
        for cid in range(len(CLASS_NAMES))
    ]
    grid = Image.new("RGB", (per_class * tile, len(CLASS_NAMES) * tile), "white")
    for r, row in enumerate(rows):
        for c, sample in enumerate(row):
            with Image.open(sample.image_path) as im:
                img = im.convert("RGB").resize((tile, tile))
            sx, sy = tile / sample.width, tile / sample.height
            draw = ImageDraw.Draw(img)
            for a in sample.objects:
                b, color = a.box, _COLORS[a.class_id % len(_COLORS)]
                draw.rectangle(
                    (b.xmin * sx, b.ymin * sy, b.xmax * sx, b.ymax * sy), outline=color, width=2
                )
            draw.text((4, 2), CLASS_NAMES[r], fill="yellow")
            grid.paste(img, (c * tile, r * tile))
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
