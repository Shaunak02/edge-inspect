from pathlib import Path

import pytest
import yaml

from edge_inspect.data.classes import CLASS_NAMES, class_id
from edge_inspect.data.voc import VocBox, VocParseError, parse_voc_xml

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[3]


# ---- classes -------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("crazing", 0),
        ("rolled-in_scale", 4),
        ("Rolled-in scale", 4),
        ("pitted surface", 3),
        ("PITTED_SURFACE", 3),
        ("scratch", None),
        ("", None),
    ],
)
def test_class_id_tolerates_spelling_variants(name: str, expected: int | None) -> None:
    assert class_id(name) == expected


def test_ultralytics_yaml_matches_class_order() -> None:
    config = yaml.safe_load((REPO_ROOT / "configs" / "neu_det.yaml").read_text(encoding="utf-8"))
    assert "path" not in config, "a relative path: would resolve against Ultralytics' datasets_dir"
    assert [config["names"][i] for i in range(len(config["names"]))] == list(CLASS_NAMES)


# ---- VOC parsing ---------------------------------------------------------------------------------
def test_parse_valid_xml() -> None:
    ann = parse_voc_xml(FIXTURES / "valid.xml")
    assert ann.filename == "crazing_1.jpg"
    assert (ann.width, ann.height) == (200, 200)
    assert [o.name for o in ann.objects] == ["crazing", "rolled-in_scale"]
    assert ann.objects[0].box == VocBox(2, 2, 193, 194)
    assert ann.objects[1].box == VocBox(10.5, 20, 60, 80.25)  # float coordinates accepted


@pytest.mark.parametrize(
    ("fixture", "message"),
    [("malformed.xml", "invalid XML"), ("missing_bndbox.xml", "missing <bndbox>")],
)
def test_parse_rejects_bad_files(fixture: str, message: str) -> None:
    with pytest.raises(VocParseError, match=message):
        parse_voc_xml(FIXTURES / fixture)


def test_parse_rejects_non_numeric_coordinate(tmp_path: Path) -> None:
    xml = tmp_path / "a.xml"
    xml.write_text(
        "<annotation><object><name>crazing</name><bndbox><xmin>a</xmin><ymin>1</ymin>"
        "<xmax>2</xmax><ymax>3</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )
    with pytest.raises(VocParseError, match="not a number"):
        parse_voc_xml(xml)


def test_parse_missing_size_gives_none(tmp_path: Path) -> None:
    xml = tmp_path / "a.xml"
    xml.write_text("<annotation></annotation>", encoding="utf-8")
    ann = parse_voc_xml(xml)
    assert (ann.width, ann.height, ann.objects) == (None, None, ())
