from collections.abc import Callable, Sequence
from pathlib import Path

from edge_inspect.data.validate import validate_dataset
from edge_inspect.data.voc import VocBox

GOOD = (20.0, 30.0, 120.0, 150.0)


def messages(report_issues: Sequence[object]) -> str:
    return "\n".join(str(i) for i in report_issues)


def test_clean_dataset_is_ok(make_dataset: Callable[[int], Path]) -> None:
    samples, report = validate_dataset(make_dataset(3))
    assert report.ok, report.format()
    assert not report.warnings
    assert len(samples) == 18
    assert [s.name for s in samples] == sorted(s.name for s in samples)


def test_empty_folder_is_error(tmp_path: Path) -> None:
    samples, report = validate_dataset(tmp_path)
    assert not report.ok
    assert samples == []


def test_unknown_class_is_error(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("rust", GOOD)])
    samples, report = validate_dataset(root)
    assert not report.ok
    assert "unknown class 'rust'" in messages(report.errors)
    assert samples == []


def test_degenerate_box_is_error(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", (50, 30, 50, 150))])
    _, report = validate_dataset(root)
    assert "degenerate" in messages(report.errors)


def test_box_outside_image_is_error(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", (210, 10, 250, 50))])
    _, report = validate_dataset(root)
    assert "entirely outside" in messages(report.errors)


def test_large_overflow_is_error(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", (10, 10, 205, 50))])
    _, report = validate_dataset(root)
    assert "exceeds" in messages(report.errors)


def test_small_overflow_is_clipped_with_warning(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", (-1, 10, 201, 50))])
    samples, report = validate_dataset(root)
    assert report.ok, report.format()
    assert "clipped" in messages(report.warnings)
    assert samples[0].objects[0].box == VocBox(0, 10, 200, 50)


def test_real_image_size_wins_over_xml_size(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", GOOD)], image_size=(200, 200), xml_size=(100, 100))
    samples, report = validate_dataset(root)
    assert report.ok
    assert "<size> 100x100 != image 200x200" in messages(report.warnings)
    assert (samples[0].width, samples[0].height) == (200, 200)


def test_no_objects_is_background_with_warning(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [])
    samples, report = validate_dataset(root)
    assert report.ok
    assert "background" in messages(report.warnings)
    assert samples[0].primary_class is None


def test_duplicate_box_is_dropped_with_warning(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", GOOD), ("crazing", GOOD)])
    samples, report = validate_dataset(root)
    assert report.ok
    assert "duplicate box" in messages(report.warnings)
    assert len(samples[0].objects) == 1


def test_orphans_are_errors(make_sample: Callable[..., Path]) -> None:
    make_sample("img_only", [], xml=False)
    root = make_sample("xml_only", [("crazing", GOOD)], image=False)
    _, report = validate_dataset(root)
    errors = messages(report.errors)
    assert "image has no XML" in errors
    assert "XML has no matching image" in errors


def test_duplicate_stem_is_error(make_sample: Callable[..., Path]) -> None:
    root = make_sample("x_1", [("crazing", GOOD)])
    other = root / "other" / "x_1.jpg"
    other.parent.mkdir()
    other.write_bytes((root / "images" / "x_1.jpg").read_bytes())
    _, report = validate_dataset(root)
    assert "duplicate file stem" in messages(report.errors)


def test_empty_and_corrupt_files_are_errors(make_sample: Callable[..., Path]) -> None:
    make_sample("a_1", [("crazing", GOOD)])
    root = make_sample("b_1", [("crazing", GOOD)])
    (root / "annotations" / "a_1.xml").write_text("", encoding="utf-8")
    (root / "images" / "b_1.jpg").write_bytes(b"not an image")
    _, report = validate_dataset(root)
    errors = messages(report.errors)
    assert "empty file" in errors
    assert "cannot read image" in errors


def test_primary_class_majority_then_lowest_id(make_sample: Callable[..., Path]) -> None:
    b2 = (130.0, 30.0, 180.0, 90.0)
    b3 = (10.0, 160.0, 60.0, 190.0)
    make_sample("a_1", [("scratches", GOOD), ("patches", b2), ("scratches", b3)])
    root = make_sample("b_1", [("scratches", GOOD), ("patches", b2)])
    samples, _ = validate_dataset(root)
    by_name = {s.name: s for s in samples}
    assert by_name["a_1.jpg"].primary_class == 5  # scratches: 2 vs 1
    assert by_name["b_1.jpg"].primary_class == 2  # tie -> lowest id (patches)
