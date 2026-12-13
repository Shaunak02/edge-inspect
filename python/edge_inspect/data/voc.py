"""Pascal VOC XML parsing and VOC -> YOLO box conversion."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


class VocParseError(ValueError):
    """Raised when a VOC XML file is malformed or misses required fields."""


@dataclass(frozen=True)
class VocBox:
    """Box corners in pixels, exactly as stored in the VOC <bndbox>."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class YoloBox:
    """Box centre and size, normalised by the image width/height to [0, 1]."""

    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class VocObject:
    name: str
    box: VocBox


@dataclass(frozen=True)
class VocAnnotation:
    xml_path: Path
    filename: str | None  # <filename>; informational only (often wrong or missing in NEU-DET)
    width: int | None  # <size>; may disagree with the real image, which wins
    height: int | None
    objects: tuple[VocObject, ...]


def _optional_int(parent: ET.Element | None, tag: str) -> int | None:
    if parent is None:
        return None
    text = parent.findtext(tag)
    try:
        value = int(float(text)) if text is not None else None
    except ValueError:
        return None
    return value if value and value > 0 else None


def _required_float(parent: ET.Element, tag: str, where: str) -> float:
    text = parent.findtext(tag)
    if text is None or not text.strip():
        raise VocParseError(f"{where}: missing <{tag}>")
    try:
        return float(text)
    except ValueError as exc:
        raise VocParseError(f"{where}: <{tag}> is not a number: {text!r}") from exc


def parse_voc_xml(path: Path) -> VocAnnotation:
    """Parse one VOC annotation file.

    Only checks structure (well-formed XML, required tags, numeric coordinates). Semantic checks
    (known classes, boxes inside the image) live in validate.py.

    Raises:
        VocParseError: if the file is not valid VOC.
    """
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise VocParseError(f"{path.name}: invalid XML ({exc})") from exc
    if root.tag != "annotation":
        raise VocParseError(f"{path.name}: root element is <{root.tag}>, expected <annotation>")

    size = root.find("size")
    objects: list[VocObject] = []
    for i, obj in enumerate(root.findall("object")):
        where = f"{path.name}: object {i}"
        name = (obj.findtext("name") or "").strip()
        if not name:
            raise VocParseError(f"{where}: missing <name>")
        bndbox = obj.find("bndbox")
        if bndbox is None:
            raise VocParseError(f"{where}: missing <bndbox>")
        box = VocBox(*(_required_float(bndbox, t, where) for t in ("xmin", "ymin", "xmax", "ymax")))
        objects.append(VocObject(name=name, box=box))

    return VocAnnotation(
        xml_path=path,
        filename=root.findtext("filename"),
        width=_optional_int(size, "width"),
        height=_optional_int(size, "height"),
        objects=tuple(objects),
    )


def voc_to_yolo(box: VocBox, img_w: int, img_h: int) -> YoloBox:
    """Convert a Pascal VOC pixel box to a normalised YOLO box.

    TODO(owner): implement this function and its test (python/tests/data/test_voc_to_yolo.py).

    Args:
        box: corners in pixels as stored in the VOC XML. Validation guarantees
            0 <= xmin < xmax <= img_w and 0 <= ymin < ymax <= img_h (slight overflows are clipped).
        img_w: real image width in pixels (from the image file, not from the XML <size>).
        img_h: real image height in pixels.

    Returns:
        YoloBox(x_center, y_center, width, height), each divided by the image width/height,
        so every value lies in [0, 1].

    Decide, document here, and pin down in your test:
        - Are VOC coordinates 0- or 1-based, and is xmax inclusive?
          (Is the box width `xmax - xmin` or `xmax - xmin + 1`?)
        - What happens if the arithmetic yields a value slightly outside [0, 1]?
        - What happens if img_w or img_h is not positive?
    """
    raise NotImplementedError("voc_to_yolo() is the owner's task, see its docstring")
