"""Reference pipeline: hand-checked cases (run in CI) and comparisons with Ultralytics (local)."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from edge_inspect.reference import (
    PAD_VALUE,
    Detections,
    box_iou,
    decode,
    detect,
    letterbox,
    letterbox_info,
    nms,
    preprocess,
    to_input,
    unletterbox,
)

RNG_SEED = 1234


def f32(values: Any) -> Any:
    return np.asarray(values, dtype=np.float32)


def dets(boxes: Sequence[Sequence[float]], scores: list[float], classes: list[int]) -> Detections:
    return Detections(
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        class_ids=np.asarray(classes, dtype=np.int64),
    )


def raw_output(rows: list[tuple[float, float, float, float, list[float]]], nc: int = 6) -> Any:
    """Build a [4 + nc, A] output from (cx, cy, w, h, class scores) per anchor."""
    out = np.zeros((4 + nc, len(rows)), dtype=np.float32)
    for a, (cx, cy, w, h, scores) in enumerate(rows):
        out[:4, a] = (cx, cy, w, h)
        out[4:, a] = scores
    return out


# ---- letterbox ---------------------------------------------------------------------------------


def test_letterbox_square_neu_image_is_resized_without_padding() -> None:
    info = letterbox_info(200, 200)
    assert (info.new_h, info.new_w) == (256, 256)
    assert (info.top, info.bottom, info.left, info.right) == (0, 0, 0, 0)
    assert info.gain_x == info.gain_y == 1.28


def test_letterbox_wide_image_pads_top_and_bottom_with_114() -> None:
    img = np.full((100, 200, 3), 7, dtype=np.uint8)
    canvas, info = letterbox(img)
    assert canvas.shape == (256, 256, 3)
    assert canvas.dtype == np.uint8
    assert (info.new_h, info.new_w, info.top, info.bottom) == (128, 256, 64, 64)
    assert (canvas[:64] == PAD_VALUE).all()
    assert (canvas[64 + 128 :] == PAD_VALUE).all()
    assert (canvas[64 : 64 + 128] == 7).all()  # a constant image stays constant after resizing


def test_letterbox_odd_padding_puts_extra_pixel_bottom_right() -> None:
    info = letterbox_info(101, 256)  # r = 1, dh = 155 -> 77.5 per side
    assert (info.top, info.bottom) == (77, 78)
    info = letterbox_info(256, 101)
    assert (info.left, info.right) == (77, 78)


def test_letterbox_rounds_half_to_even_like_python() -> None:
    # r = 0.5 and 301 * 0.5 = 150.5: Python's round() gives 150 (std::round would give 151).
    info = letterbox_info(512, 301)
    assert (info.new_h, info.new_w) == (256, 150)
    assert info.left + info.new_w + info.right == 256


def test_letterbox_keeps_thin_images_at_least_one_pixel() -> None:
    info = letterbox_info(1, 1000)
    assert (info.new_h, info.new_w) == (1, 256)
    assert info.top + info.new_h + info.bottom == 256


def test_letterbox_grayscale_equals_replicated_bgr() -> None:
    gray = np.random.default_rng(RNG_SEED).integers(0, 256, (90, 140), dtype=np.uint8)
    bgr = np.repeat(gray[:, :, None], 3, axis=2)
    a, info_a = letterbox(gray)
    b, info_b = letterbox(bgr)
    assert info_a == info_b
    assert np.array_equal(a, b)


def test_letterbox_already_target_size_is_unchanged() -> None:
    img = np.random.default_rng(RNG_SEED).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    canvas, _ = letterbox(img)
    assert np.array_equal(canvas, img)


def test_letterbox_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="uint8"):
        letterbox(np.zeros((10, 10, 3), dtype=np.float32))  # type: ignore[arg-type, unused-ignore]
    with pytest.raises(ValueError, match="shape"):
        letterbox(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="positive"):
        letterbox_info(0, 10)


def test_border_adds_pad_on_every_side() -> None:
    img = np.full((100, 200, 3), 7, dtype=np.uint8)
    canvas, info = letterbox(img, 256, border=16)
    assert canvas.shape == (288, 288, 3)
    assert (info.top, info.bottom, info.left, info.right) == (80, 80, 16, 16)
    assert (canvas[:80] == PAD_VALUE).all()
    assert (canvas[:, :16] == PAD_VALUE).all()
    assert (canvas[80:208, 16:272] == 7).all()


def test_preprocess_is_letterbox_256_with_16px_border() -> None:
    img = np.random.default_rng(RNG_SEED).integers(0, 256, (200, 200), dtype=np.uint8)
    x, info = preprocess(img)
    assert x.shape == (1, 3, 288, 288)
    assert (info.new_h, info.new_w, info.top, info.left) == (256, 256, 16, 16)
    canvas, _ = letterbox(img, 256, border=16)
    np.testing.assert_array_equal(x, to_input(canvas))


def test_to_input_is_nchw_rgb_float_in_unit_range() -> None:
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    canvas[..., 0] = 255  # blue in BGR
    canvas[..., 2] = 51  # red in BGR
    x = to_input(canvas)
    assert x.shape == (1, 3, 256, 256)
    assert x.dtype == np.float32
    assert x.flags["C_CONTIGUOUS"]
    assert (x[0, 0] == np.float32(51) / np.float32(255)).all()  # channel 0 is red
    assert (x[0, 1] == 0).all()
    assert (x[0, 2] == 1).all()  # channel 2 is blue


# ---- decode ------------------------------------------------------------------------------------


def test_decode_converts_center_boxes_and_takes_best_class() -> None:
    out = raw_output([(100, 50, 20, 10, [0.1, 0.9, 0.3, 0, 0, 0])])
    d = decode(out, conf=0.25)
    np.testing.assert_array_equal(d.boxes, [[90, 45, 110, 55]])
    np.testing.assert_array_equal(d.scores, f32([0.9]))
    np.testing.assert_array_equal(d.class_ids, [1])


def test_decode_threshold_is_strict_and_keeps_anchor_order() -> None:
    out = raw_output(
        [
            (10, 10, 4, 4, [0.25, 0, 0, 0, 0, 0]),  # exactly conf: dropped
            (20, 20, 4, 4, [0, 0, 0, 0, 0, 0.3]),
            (30, 30, 4, 4, [0, 0.8, 0, 0, 0, 0]),
            (40, 40, 4, 4, [0.2, 0.2, 0.2, 0.2, 0.2, 0.2]),  # many classes, none above conf
        ]
    )
    d = decode(out, conf=0.25)
    np.testing.assert_array_equal(d.class_ids, [5, 1])
    np.testing.assert_array_equal(d.boxes[:, 0], [18, 28])


def test_decode_tie_between_classes_picks_lowest_class_id() -> None:
    d = decode(raw_output([(10, 10, 4, 4, [0, 0, 0.7, 0, 0.7, 0])]))
    np.testing.assert_array_equal(d.class_ids, [2])


def test_decode_no_candidates_gives_empty_arrays() -> None:
    d = decode(raw_output([(10, 10, 4, 4, [0.1] * 6)]))
    assert len(d) == 0
    assert d.boxes.shape == (0, 4)
    assert d.class_ids.dtype == np.int64


def test_decode_rejects_wrong_layout() -> None:
    with pytest.raises(ValueError, match="anchors"):
        decode(np.zeros((1, 10, 1344), dtype=np.float32))  # batch dim not removed


# ---- IoU and NMS -------------------------------------------------------------------------------


def test_box_iou_values() -> None:
    box = f32([0, 0, 10, 10])
    boxes = f32([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 0, 0]])
    np.testing.assert_allclose(box_iou(box, boxes), [1, 1 / 3, 0, 0], rtol=1e-6)


def test_box_iou_zero_area_boxes_give_zero_not_nan() -> None:
    point = f32([5, 5, 5, 5])
    assert box_iou(point, f32([[5, 5, 5, 5]]))[0] == 0


def test_nms_suppresses_same_class_keeps_other_class() -> None:
    d = dets(
        [[0, 0, 10, 10], [1, 0, 11, 10], [1, 0, 11, 10]],
        [0.9, 0.8, 0.7],
        [0, 0, 1],
    )
    kept = nms(d, iou=0.5)
    np.testing.assert_array_equal(kept.scores, f32([0.9, 0.7]))
    np.testing.assert_array_equal(kept.class_ids, [0, 1])


def test_nms_iou_equal_to_threshold_is_not_suppressed() -> None:
    d = dets([[0, 0, 2, 1], [0, 0, 1, 1]], [0.9, 0.8], [0, 0])  # IoU exactly 0.5
    assert len(nms(d, iou=0.5)) == 2
    assert len(nms(d, iou=0.49)) == 1


def test_nms_is_greedy_not_transitive() -> None:
    # A overlaps B, B overlaps C, A does not overlap C: B is suppressed by A, so C survives.
    d = dets([[0, 0, 10, 10], [4, 0, 14, 10], [8, 0, 18, 10]], [0.9, 0.8, 0.7], [0, 0, 0])
    kept = nms(d, iou=0.3)
    np.testing.assert_array_equal(kept.scores, f32([0.9, 0.7]))


def test_nms_sorts_by_score_and_respects_max_det() -> None:
    boxes = [[i * 20, 0, i * 20 + 10, 10] for i in range(5)]
    d = dets(boxes, [0.3, 0.9, 0.5, 0.7, 0.6], [0] * 5)
    kept = nms(d, max_det=3)
    np.testing.assert_array_equal(kept.scores, f32([0.9, 0.7, 0.6]))


def test_nms_empty_input() -> None:
    kept = nms(dets([], [], []))
    assert len(kept) == 0
    assert kept.boxes.shape == (0, 4)


# ---- unletterbox -------------------------------------------------------------------------------


def test_unletterbox_inverts_the_letterbox_mapping() -> None:
    info = letterbox_info(100, 200)  # gain 1.28, top padding 64
    original = f32([[10, 20, 50, 80], [0, 0, 200, 100]])
    in_input = original.copy()
    in_input[:, [0, 2]] = in_input[:, [0, 2]] * info.gain_x + info.left
    in_input[:, [1, 3]] = in_input[:, [1, 3]] * info.gain_y + info.top
    np.testing.assert_allclose(unletterbox(in_input, info), original, atol=1e-4)


def test_unletterbox_clips_to_the_original_image() -> None:
    info = letterbox_info(100, 200)
    out = unletterbox(f32([[-5, 10, 300, 250]]), info)
    np.testing.assert_allclose(out, [[0, 0, 200, 100]])


def test_detect_runs_the_whole_pipeline_with_a_fake_model() -> None:
    img = np.zeros((100, 200), dtype=np.uint8)  # padded 64 px top and bottom, plus the border

    def fake_model(x: Any) -> Any:
        assert x.shape == (1, 3, 288, 288)
        # one box centred in the input, 64 x 64 px, class 3
        return raw_output([(144, 144, 64, 64, [0, 0, 0, 0.9, 0, 0])])[None]

    d = detect(img, fake_model)
    np.testing.assert_allclose(d.boxes, [[75, 25, 125, 75]], atol=1e-4)
    np.testing.assert_array_equal(d.class_ids, [3])


# ---- comparisons with Ultralytics (local only) -------------------------------------------------

SIZES = [(200, 200), (100, 200), (512, 301), (37, 256), (256, 256), (1, 999), (480, 640)]


@pytest.mark.needs_ultralytics
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_letterbox_matches_ultralytics(h: int, w: int) -> None:
    from ultralytics.data.augment import LetterBox

    img = np.random.default_rng(h * 1000 + w).integers(0, 256, (h, w, 3), dtype=np.uint8)
    expected = LetterBox(256, auto=False, stride=32)(image=img)
    canvas, _ = letterbox(img)
    assert np.array_equal(canvas, expected)


@pytest.mark.needs_ultralytics
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_border_matches_ultralytics_second_letterbox(h: int, w: int) -> None:
    from ultralytics.data.augment import LetterBox

    img = np.random.default_rng(h * 1000 + w).integers(0, 256, (h, w, 3), dtype=np.uint8)
    content = LetterBox(256, auto=False)(image=img)
    expected = LetterBox(288, auto=False, scaleup=False)(image=content)  # as val's batch shape
    canvas, _ = letterbox(img, 256, border=16)
    assert np.array_equal(canvas, expected)


@pytest.mark.needs_ultralytics
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_unletterbox_matches_ultralytics_scale_boxes(h: int, w: int) -> None:
    from ultralytics.utils.ops import scale_boxes

    rng = np.random.default_rng(h * 1000 + w)
    xy = rng.uniform(-10, 266, (50, 2)).astype(np.float32)
    wh = rng.uniform(0, 100, (50, 2)).astype(np.float32)
    boxes = np.concatenate([xy, xy + wh], axis=1)
    expected = scale_boxes((256, 256), boxes.copy(), (h, w))
    np.testing.assert_array_equal(unletterbox(boxes, letterbox_info(h, w)), expected)


@pytest.mark.needs_ultralytics
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("conf", "iou"), [(0.25, 0.5), (0.001, 0.7)])
def test_decode_nms_matches_ultralytics(seed: int, conf: float, iou: float) -> None:
    import torch
    from ultralytics.utils.nms import (
        non_max_suppression,
    )

    # Synthetic output with clustered boxes so NMS has real work: 1344 anchors, 6 classes.
    rng = np.random.default_rng(seed)
    centres = rng.uniform(20, 236, (12, 2))
    pick = rng.integers(0, 12, 1344)
    cxcy = centres[pick] + rng.normal(0, 4, (1344, 2))
    wh = rng.uniform(10, 60, (1344, 2))
    logits = rng.normal(-3, 2, (1344, 6))
    out = np.concatenate([cxcy, wh, 1 / (1 + np.exp(-logits))], axis=1).T.astype(np.float32)

    ours = nms(decode(out, conf), iou, max_det=300)
    # Ultralytics separates classes by adding class * 7680 to the coordinates. In float32 that
    # rounds IoUs near the threshold (seed 0: 0.500046 -> 0.499963, so it keeps a box that exact
    # per-class NMS suppresses). In float64 the offset is exact, so compare the algorithm there.
    theirs = non_max_suppression(torch.from_numpy(out[None]).double(), conf, iou, max_det=300)
    expected = theirs[0].numpy()
    assert len(ours) == len(expected) > 0
    np.testing.assert_allclose(ours.boxes, expected[:, :4], rtol=0, atol=1e-4)
    np.testing.assert_array_equal(ours.scores, expected[:, 4].astype(np.float32))
    np.testing.assert_array_equal(ours.class_ids, expected[:, 5].astype(np.int64))
