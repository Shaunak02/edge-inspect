import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from edge_inspect.data.prepare import extract_archive, main
from edge_inspect.data.stats import compute_stats, format_table, plot_box_sizes, plot_class_counts
from edge_inspect.data.validate import validate_dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / "configs" / "neu_det.yaml"


def run(src: Path, tmp_path: Path, *extra: str) -> int:
    return main(
        [
            "--src", str(src),
            "--out", str(tmp_path / "out"),
            "--splits-dir", str(tmp_path / "splits"),
            "--figures-dir", str(tmp_path / "figures"),
            "--config", str(CONFIG),
            *extra,
        ]
    )  # fmt: skip


def zip_folder(folder: Path, archive: Path, prefix: str = "NEU-DET/") -> Path:
    with zipfile.ZipFile(archive, "w") as zf:
        for p in folder.rglob("*"):
            if p.is_file():
                zf.write(p, prefix + p.relative_to(folder).as_posix())
    return archive


# ---- archive handling ----------------------------------------------------------------------------
def test_extract_rejects_zip_slip(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        extract_archive(archive, tmp_path / "dest")
    assert not (tmp_path / "escaped.txt").exists()


def test_extract_rejects_non_archive(tmp_path: Path) -> None:
    not_zip = tmp_path / "data.rar"
    not_zip.write_bytes(b"Rar!\x1a\x07\x00")
    with pytest.raises(ValueError, match="extract it first"):
        extract_archive(not_zip, tmp_path / "dest")


# ---- CLI paths that stop before writing labels ---------------------------------------------------
def test_missing_src_is_usage_error(tmp_path: Path) -> None:
    assert run(tmp_path / "nope", tmp_path) == 2


def test_validation_error_exits_1_and_writes_nothing(
    make_sample: Callable[..., Path], tmp_path: Path
) -> None:
    root = make_sample("x_1", [("rust", (1, 1, 50, 50))])
    assert run(root, tmp_path, "--make-split") == 1
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "splits").exists()


def test_without_lists_and_without_make_split_exits_1(
    make_dataset: Callable[[int], Path], tmp_path: Path
) -> None:
    assert run(make_dataset(2), tmp_path) == 1


# ---- full runs (need the owner's voc_to_yolo) ----------------------------------------------------
@pytest.mark.usefixtures("requires_voc_to_yolo")
def test_full_run_from_zip_then_reuse_lists(
    make_dataset: Callable[[int], Path], tmp_path: Path
) -> None:
    archive = zip_folder(make_dataset(20), tmp_path / "neu.zip")
    assert run(archive, tmp_path, "--make-split") == 0

    out = tmp_path / "out"
    for split, n in (("train", 84), ("val", 18), ("test", 18)):  # 20/class -> 14/3/3
        assert len(list((out / "images" / split).iterdir())) == n
        assert len(list((out / "labels" / split).glob("*.txt"))) == n
        assert len((tmp_path / "splits" / f"{split}.txt").read_text().split()) == n
    assert (out / "neu_det.yaml").read_text() == CONFIG.read_text()
    assert (tmp_path / "figures" / "preview_neu_det.png").is_file()

    label = next((out / "labels" / "train").glob("*.txt")).read_text().split()
    assert len(label) == 5
    assert all(0.0 <= float(v) <= 1.0 for v in label[1:])

    lists_before = (tmp_path / "splits" / "train.txt").read_text()
    assert run(archive, tmp_path) == 0  # reuses the committed lists
    assert (tmp_path / "splits" / "train.txt").read_text() == lists_before


@pytest.mark.usefixtures("requires_voc_to_yolo")
def test_lists_not_matching_dataset_exit_1(
    make_dataset: Callable[[int], Path], make_sample: Callable[..., Path], tmp_path: Path
) -> None:
    root = make_dataset(5)
    assert run(root, tmp_path, "--make-split") == 0
    make_sample("crazing_99", [("crazing", (20, 30, 120, 150))])
    assert run(root, tmp_path) == 1


# ---- stats (no voc_to_yolo needed) ---------------------------------------------------------------
def test_stats_table_and_charts(make_dataset: Callable[[int], Path], tmp_path: Path) -> None:
    samples, _ = validate_dataset(make_dataset(4))
    names = [s.name for s in samples]
    splits = {"train": names[:16], "val": names[16:20], "test": names[20:]}
    stats = compute_stats(samples, splits)
    assert sum(stats.images["train"].values()) == 16
    assert sum(sum(v.values()) for v in stats.instances.values()) == 24
    assert "crazing" in format_table(stats)
    plot_class_counts(stats, tmp_path / "counts.png")
    plot_box_sizes(stats, tmp_path / "sizes.png")
    assert (tmp_path / "counts.png").stat().st_size > 0
    assert (tmp_path / "sizes.png").stat().st_size > 0
