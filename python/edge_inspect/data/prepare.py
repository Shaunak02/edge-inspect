"""Convert NEU-DET (Pascal VOC) into a YOLO dataset.

    python -m edge_inspect.data.prepare --src <zip | folder> --out data/neu_det [--make-split]

Steps: extract (if an archive) -> validate -> split (committed lists, or --make-split) ->
write images/ and labels/ per split + neu_det.yaml -> stats, charts, preview.
Exit codes: 0 OK, 1 validation or split error, 2 usage error.

Run from the repository root (default paths are relative to it).
"""

import argparse
import json
import shutil
import sys
import tarfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from edge_inspect.data.split import (
    DEFAULT_SEED,
    SPLIT_NAMES,
    check_split_matches,
    read_split_lists,
    stratified_split,
    write_split_lists,
)
from edge_inspect.data.stats import (
    compute_stats,
    format_table,
    plot_box_sizes,
    plot_class_counts,
    preview_grid,
)
from edge_inspect.data.validate import Sample, validate_dataset
from edge_inspect.data.voc import YoloBox, voc_to_yolo


def extract_archive(archive: Path, dest: Path) -> Path:
    """Extract a zip or tar archive into `dest` (emptied first) and return `dest`.

    Rejects members that would land outside `dest` ("zip slip": names like ../../x or /etc/x).

    Raises:
        ValueError: unsupported format or unsafe member path.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    dest_resolved = dest.resolve()

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if not (dest_resolved / name).resolve().is_relative_to(dest_resolved):
                    raise ValueError(f"unsafe path in archive: {name!r}")
            zf.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")  # "data" filter rejects unsafe paths and links
    else:
        raise ValueError(
            f"{archive}: not a zip or tar archive (for .rar, extract it first and pass the folder)"
        )
    return dest


def format_label_line(cls: int, box: YoloBox) -> str:
    return f"{cls} {box.x_center:.6f} {box.y_center:.6f} {box.width:.6f} {box.height:.6f}"


def write_yolo_dataset(
    samples: Sequence[Sample], splits: Mapping[str, list[str]], out: Path
) -> None:
    """Write out/images/<split>/<name> and out/labels/<split>/<stem>.txt.

    All labels are converted before anything on disk is touched, so a conversion error leaves the
    previous output intact.
    """
    by_name = {s.name: s for s in samples}
    labels = {
        s.name: "".join(
            format_label_line(a.class_id, voc_to_yolo(a.box, s.width, s.height)) + "\n"
            for a in s.objects
        )
        for s in samples
    }
    for split in SPLIT_NAMES:
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        for d in (img_dir, lbl_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        for name in splits[split]:
            shutil.copy2(by_name[name].image_path, img_dir / name)
            (lbl_dir / f"{Path(name).stem}.txt").write_text(
                labels[name], encoding="utf-8", newline="\n"
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m edge_inspect.data.prepare",
        description="Convert NEU-DET (Pascal VOC) into a YOLO dataset.",
    )
    p.add_argument("--src", type=Path, required=True, help="NEU-DET .zip/.tar or extracted folder")
    p.add_argument("--out", type=Path, default=Path("data/neu_det"), help="output dataset folder")
    p.add_argument(
        "--make-split",
        action="store_true",
        help="(re)generate the split lists instead of reading the committed ones",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed for --make-split")
    p.add_argument("--splits-dir", type=Path, default=Path("configs/splits"))
    p.add_argument("--config", type=Path, default=Path("configs/neu_det.yaml"))
    p.add_argument("--figures-dir", type=Path, default=Path("docs/images"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src: Path = args.src
    out: Path = args.out

    if not src.exists():
        print(f"error: --src {src} does not exist", file=sys.stderr)
        return 2
    if not args.config.is_file():
        print(f"error: --config {args.config} not found (run from the repo root)", file=sys.stderr)
        return 2

    root = src
    if src.is_file():
        print(f"Extracting {src} ...")
        try:
            root = extract_archive(src, out / "_raw")
        except (ValueError, OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    samples, report = validate_dataset(root)
    print(report.format())
    if not report.ok:
        print("error: validation failed, nothing written", file=sys.stderr)
        return 1

    if args.make_split:
        splits = stratified_split(((s.name, s.primary_class) for s in samples), seed=args.seed)
        write_split_lists(splits, args.splits_dir)
        print(f"Wrote new split lists to {args.splits_dir} (seed {args.seed}); commit them.")
    else:
        try:
            splits = read_split_lists(args.splits_dir)
        except FileNotFoundError as exc:
            print(
                f"error: {exc}. Run once with --make-split and commit the lists.", file=sys.stderr
            )
            return 1
        problems = check_split_matches(splits, {s.name for s in samples})
        if problems:
            print("error: split lists do not match the dataset:", file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            return 1

    write_yolo_dataset(samples, splits, out)
    shutil.copyfile(args.config, out / "neu_det.yaml")
    print(
        f"Wrote YOLO dataset to {out} ({', '.join(f'{s}: {len(splits[s])}' for s in SPLIT_NAMES)})"
    )

    stats = compute_stats(samples, splits)
    print(format_table(stats))
    (out / "stats.json").write_text(json.dumps(stats.to_dict(), indent=2) + "\n", encoding="utf-8")
    figures: Path = args.figures_dir
    plot_class_counts(stats, figures / "neu_det_class_counts.png")
    plot_box_sizes(stats, figures / "neu_det_box_sizes.png")
    preview_grid(samples, figures / "preview_neu_det.png")
    print(f"Charts written to {figures} (preview_*.png is gitignored: it contains dataset images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
