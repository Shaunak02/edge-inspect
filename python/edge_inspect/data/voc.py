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

    Convention: coordinates are continuous pixel-edge positions, 0-based, xmax/ymax exclusive.
    So the box spans [xmin, xmax) and its width is `xmax - xmin` (no +1), and its centre is
    `(xmin + xmax) / 2`. A box covering the whole image is (0, 0, W, H) -> (0.5, 0.5, 1, 1).
    Why: it is the same convention validate.py uses (valid range [0, W], clipping to it), the one
    YOLO and our C++ decoder use (continuous coordinates), and it maps the valid input range
    exactly onto [0, 1]. The original VOC devkit uses 1-based inclusive indices; on 200 px
    NEU-DET images the difference is < 1 px (< 0.5 %), far below annotation noise.

    Args:
        box: corners in pixels as stored in the VOC XML, already validated/clipped so that
            0 <= xmin < xmax <= img_w and 0 <= ymin < ymax <= img_h.
        img_w: real image width in pixels (from the image file, not from the XML <size>).
        img_h: real image height in pixels.

    Returns:
        YoloBox(x_center, y_center, width, height); x values divided by img_w, y values by img_h.
        Every value lies in [0, 1] (exactly: for 0 <= a <= W, IEEE division gives a / W <= 1),
        so no clamping is needed.

    Raises:
        ValueError: if the image size is not positive or the box violates the contract above.
            No silent clamping: a bad box here means validation was skipped, which is a bug.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"image size must be positive, got {img_w}x{img_h}")
    if not (0 <= box.xmin < box.xmax <= img_w and 0 <= box.ymin < box.ymax <= img_h):
        raise ValueError(f"box {box} is degenerate or outside the {img_w}x{img_h} image")

    return YoloBox(
        x_center=(box.xmin + box.xmax) / 2 / img_w,
        y_center=(box.ymin + box.ymax) / 2 / img_h,
        width=(box.xmax - box.xmin) / img_w,
        height=(box.ymax - box.ymin) / img_h,
    )
