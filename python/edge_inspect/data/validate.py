"""Find image/XML pairs in a NEU-DET folder and validate them.

Hard errors (the caller must exit non-zero):
    unparsable or empty XML/image, unknown class, image without XML or XML without image,
    duplicate file stems, degenerate box (xmin >= xmax), box entirely outside the image,
    box exceeding the image by more than CLIP_TOLERANCE_PX.
Warnings (data is fixed or kept):
    box exceeding the image by <= CLIP_TOLERANCE_PX (clipped), XML <size> different from the
    real image size (real size wins), XML without objects (kept as background),
    duplicate box (dropped).

Files are paired by stem (crazing_1.jpg <-> crazing_1.xml), searching recursively, so both the
original NEU-DET layout and the Kaggle layout (train|validation/images/<class>/...) work.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image

from edge_inspect.data.classes import class_id
from edge_inspect.data.voc import VocBox, VocParseError, parse_voc_xml

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
CLIP_TOLERANCE_PX = 2.0


@dataclass(frozen=True)
class Issue:
    level: Literal["error", "warning"]
    file: str
    message: str


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    n_images_found: int = 0
    n_xml_found: int = 0
    n_samples: int = 0

    def error(self, file: str, message: str) -> None:
        self.issues.append(Issue("error", file, message))

    def warning(self, file: str, message: str) -> None:
        self.issues.append(Issue("warning", file, message))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def format(self, max_per_level: int = 20) -> str:
        lines = [
            "Validation report",
            f"  images found: {self.n_images_found}, XML found: {self.n_xml_found}, "
            f"valid samples: {self.n_samples}",
            f"  errors: {len(self.errors)}, warnings: {len(self.warnings)}",
        ]
        for title, issues in (("ERRORS", self.errors), ("WARNINGS", self.warnings)):
            if not issues:
                continue
            lines.append(f"{title}:")
            lines.extend(f"  {i.file}: {i.message}" for i in issues[:max_per_level])
            if len(issues) > max_per_level:
                lines.append(f"  ... and {len(issues) - max_per_level} more")
        return "\n".join(lines)


@dataclass(frozen=True)
class Annotation:
    """One validated object: class id and box (clipped to the image)."""

    class_id: int
    box: VocBox


@dataclass(frozen=True)
class Sample:
    """One validated image with its objects."""

    image_path: Path
    width: int
    height: int
    objects: tuple[Annotation, ...]

    @property
    def name(self) -> str:
        """Image file name; the key used in the split lists."""
        return self.image_path.name

    @property
    def primary_class(self) -> int | None:
        """Most frequent class in the image (ties -> lowest id); None for background images."""
        if not self.objects:
            return None
        counts = Counter(a.class_id for a in self.objects)
        return min(counts, key=lambda c: (-counts[c], c))


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _index_by_stem(paths: list[Path], root: Path, report: ValidationReport) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in paths:
        if p.stem in index:
            report.error(_rel(p, root), f"duplicate file stem, also {_rel(index[p.stem], root)}")
        else:
            index[p.stem] = p
    return index


def _check_box(box: VocBox, w: int, h: int) -> tuple[VocBox | None, str | None, bool]:
    """Return (box to keep or None, message or None, is_error)."""
    if box.xmin >= box.xmax or box.ymin >= box.ymax:
        return None, f"degenerate box {box}", True
    if box.xmax <= 0 or box.ymax <= 0 or box.xmin >= w or box.ymin >= h:
        return None, f"box entirely outside the {w}x{h} image: {box}", True
    overflow = max(-box.xmin, -box.ymin, box.xmax - w, box.ymax - h)
    if overflow > CLIP_TOLERANCE_PX:
        return None, f"box exceeds the {w}x{h} image by {overflow:g} px: {box}", True
    if overflow > 0:
        clipped = VocBox(max(box.xmin, 0), max(box.ymin, 0), min(box.xmax, w), min(box.ymax, h))
        return clipped, f"box exceeds the {w}x{h} image by {overflow:g} px, clipped", False
    return box, None, False


def _validate_pair(img: Path, xml: Path, root: Path, report: ValidationReport) -> Sample | None:
    img_rel, xml_rel = _rel(img, root), _rel(xml, root)
    for p, rel in ((img, img_rel), (xml, xml_rel)):
        if p.stat().st_size == 0:
            report.error(rel, "empty file")
            return None

    try:
        ann = parse_voc_xml(xml)
    except VocParseError as exc:
        report.error(xml_rel, str(exc))
        return None

    try:
        with Image.open(img) as im:
            w, h = im.size
    except OSError as exc:  # includes PIL.UnidentifiedImageError
        report.error(img_rel, f"cannot read image ({exc})")
        return None

    if ann.width is not None and ann.height is not None and (ann.width, ann.height) != (w, h):
        report.warning(
            xml_rel, f"<size> {ann.width}x{ann.height} != image {w}x{h}, using the image size"
        )
    if not ann.objects:
        report.warning(xml_rel, "no objects, kept as a background image")

    has_error = False
    kept: list[Annotation] = []
    for obj in ann.objects:
        cid = class_id(obj.name)
        if cid is None:
            report.error(xml_rel, f"unknown class {obj.name!r}")
            has_error = True
            continue
        box, message, is_error = _check_box(obj.box, w, h)
        if message is not None:
            (report.error if is_error else report.warning)(xml_rel, message)
        if box is None:
            has_error = True
            continue
        annotation = Annotation(cid, box)
        if annotation in kept:
            report.warning(xml_rel, f"duplicate box {box}, dropped")
            continue
        kept.append(annotation)

    if has_error:
        return None
    return Sample(image_path=img, width=w, height=h, objects=tuple(kept))


def validate_dataset(root: Path) -> tuple[list[Sample], ValidationReport]:
    """Pair images with XML files under `root` and validate every pair.

    Returns the valid samples (sorted by file name) and the report. Samples with errors are
    left out; check `report.ok` before using the result.
    """
    report = ValidationReport()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    images = [p for p in files if p.suffix.lower() in IMAGE_SUFFIXES]
    xmls = [p for p in files if p.suffix.lower() == ".xml"]
    report.n_images_found, report.n_xml_found = len(images), len(xmls)
    if not images and not xmls:
        report.error(str(root), "no images or XML files found")
        return [], report

    img_by_stem = _index_by_stem(images, root, report)
    xml_by_stem = _index_by_stem(xmls, root, report)

    samples: list[Sample] = []
    for stem in sorted(img_by_stem.keys() | xml_by_stem.keys()):
        img, xml = img_by_stem.get(stem), xml_by_stem.get(stem)
        if xml is None and img is not None:
            report.error(_rel(img, root), "image has no XML annotation")
        elif img is None and xml is not None:
            report.error(_rel(xml, root), "XML has no matching image")
        elif img is not None and xml is not None:
            sample = _validate_pair(img, xml, root, report)
            if sample is not None:
                samples.append(sample)

    samples.sort(key=lambda s: s.name)
    report.n_samples = len(samples)
    return samples, report
