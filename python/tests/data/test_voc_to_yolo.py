"""voc_to_yolo: 0-based, xmax-exclusive pixel-edge convention (see its docstring)."""

import random

import pytest

from edge_inspect.data.voc import VocBox, YoloBox, voc_to_yolo


def test_full_image_box() -> None:
    assert voc_to_yolo(VocBox(0, 0, 200, 200), 200, 200) == YoloBox(0.5, 0.5, 1.0, 1.0)


def test_known_values() -> None:
    # centre (70, 90), size 100 x 120 on a 200 x 200 image
    yolo = voc_to_yolo(VocBox(20, 30, 120, 150), 200, 200)
    assert yolo == pytest.approx(YoloBox(0.35, 0.45, 0.5, 0.6))


def test_width_is_xmax_minus_xmin_without_plus_one() -> None:
    # pins the convention: a 1 px wide box at x in [10, 11) has width 1, not 2
    yolo = voc_to_yolo(VocBox(10, 10, 11, 11), 100, 100)
    assert yolo.width == pytest.approx(0.01)
    assert yolo.x_center == pytest.approx(0.105)


def test_x_normalised_by_width_y_by_height() -> None:
    yolo = voc_to_yolo(VocBox(0, 0, 100, 100), 400, 200)
    assert yolo == pytest.approx(YoloBox(0.125, 0.25, 0.25, 0.5))


def test_float_coordinates() -> None:
    yolo = voc_to_yolo(VocBox(10.5, 20.0, 60.0, 80.25), 200, 200)
    assert yolo == pytest.approx(YoloBox(0.17625, 0.250625, 0.2475, 0.30125))


def test_roundtrip_back_to_pixels() -> None:
    box, w, h = VocBox(13, 47, 151, 199), 200, 200
    y = voc_to_yolo(box, w, h)
    back = (
        (y.x_center - y.width / 2) * w,
        (y.y_center - y.height / 2) * h,
        (y.x_center + y.width / 2) * w,
        (y.y_center + y.height / 2) * h,
    )
    assert back == pytest.approx((box.xmin, box.ymin, box.xmax, box.ymax))


def test_random_valid_boxes_stay_in_unit_range() -> None:
    rng = random.Random(0)
    for _ in range(2000):
        w, h = rng.randint(1, 640), rng.randint(1, 640)
        x0, x1 = sorted(rng.uniform(0, w) for _ in range(2))
        y0, y1 = sorted(rng.uniform(0, h) for _ in range(2))
        if x0 == x1 or y0 == y1:
            continue
        y = voc_to_yolo(VocBox(x0, y0, x1, y1), w, h)
        assert all(0.0 <= v <= 1.0 for v in (y.x_center, y.y_center, y.width, y.height))


@pytest.mark.parametrize(("w", "h"), [(0, 200), (200, 0), (-1, 200)])
def test_non_positive_image_size_raises(w: int, h: int) -> None:
    with pytest.raises(ValueError, match="image size"):
        voc_to_yolo(VocBox(1, 1, 2, 2), w, h)


@pytest.mark.parametrize(
    "box",
    [
        VocBox(50, 10, 50, 20),  # zero width
        VocBox(60, 10, 50, 20),  # inverted
        VocBox(-1, 10, 50, 20),  # left of the image
        VocBox(10, 10, 201, 20),  # right of the image
        VocBox(10, 10, 50, 201),  # below the image
    ],
)
def test_contract_violations_raise(box: VocBox) -> None:
    with pytest.raises(ValueError, match="degenerate or outside"):
        voc_to_yolo(box, 200, 200)
