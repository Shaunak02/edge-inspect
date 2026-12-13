"""Synthetic NEU-DET-like fixtures. No real dataset images are used in tests or CI."""

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from PIL import Image

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.data.voc import VocBox, voc_to_yolo

ObjectSpec = tuple[str, tuple[float, float, float, float]]  # (class name, (xmin, ymin, xmax, ymax))
GOOD_BOX = (20.0, 30.0, 120.0, 150.0)


def voc_xml(objects: Sequence[ObjectSpec], size: tuple[int, int] | None = (200, 200)) -> str:
    size_xml = ""
    if size is not None:
        size_xml = f"<size><width>{size[0]}</width><height>{size[1]}</height></size>"
    objs = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{b[0]:g}</xmin><ymin>{b[1]:g}</ymin>"
        f"<xmax>{b[2]:g}</xmax><ymax>{b[3]:g}</ymax></bndbox></object>"
        for name, b in objects
    )
    return f"<annotation><filename>x.jpg</filename>{size_xml}{objs}</annotation>"


@pytest.fixture
def make_sample(tmp_path: Path) -> Callable[..., Path]:
    """make_sample(stem, objects, *, image_size=(200, 200), xml_size=..., image=True, xml=True).

    Writes images/<stem>.jpg and annotations/<stem>.xml under tmp_path/"src", returns that root.
    """
    root = tmp_path / "src"

    def _make(
        stem: str,
        objects: Sequence[ObjectSpec],
        *,
        image_size: tuple[int, int] = (200, 200),
        xml_size: tuple[int, int] | None = (200, 200),
        image: bool = True,
        xml: bool = True,
    ) -> Path:
        if image:
            img_path = root / "images" / f"{stem}.jpg"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", image_size, color=128).save(img_path)
        if xml:
            xml_path = root / "annotations" / f"{stem}.xml"
            xml_path.parent.mkdir(parents=True, exist_ok=True)
            xml_path.write_text(voc_xml(objects, xml_size), encoding="utf-8")
        return root

    return _make


@pytest.fixture
def make_dataset(make_sample: Callable[..., Path]) -> Callable[[int], Path]:
    """make_dataset(per_class) -> root of a clean, balanced dataset (one box per image)."""

    def _make(per_class: int) -> Path:
        root = Path()
        for name in CLASS_NAMES:
            for i in range(1, per_class + 1):
                root = make_sample(f"{name}_{i}", [(name, GOOD_BOX)])
        return root

    return _make


def _voc_to_yolo_implemented() -> bool:
    try:
        voc_to_yolo(VocBox(10, 10, 20, 20), 200, 200)
    except NotImplementedError:
        return False
    return True


@pytest.fixture
def requires_voc_to_yolo() -> None:
    """Skip tests that write labels until the owner has implemented voc_to_yolo()."""
    if not _voc_to_yolo_implemented():
        pytest.skip("voc_to_yolo() not implemented yet (owner's task)")
