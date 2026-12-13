import random
from collections import Counter
from pathlib import Path

import pytest

from edge_inspect.data.split import (
    SPLIT_NAMES,
    check_split_matches,
    read_split_lists,
    stratified_split,
    write_split_lists,
)


def neu_like_items(per_class: int = 300, n_classes: int = 6) -> list[tuple[str, int | None]]:
    return [(f"c{c}_{i}.jpg", c) for c in range(n_classes) for i in range(per_class)]


def test_split_sizes_per_class_are_70_15_15() -> None:
    items = neu_like_items()
    splits = stratified_split(items)
    cls = dict(items)
    for split, expected in zip(SPLIT_NAMES, (210, 45, 45), strict=True):
        assert Counter(cls[n] for n in splits[split]) == dict.fromkeys(range(6), expected)


def test_split_is_disjoint_and_complete() -> None:
    items = neu_like_items(per_class=37)
    splits = stratified_split(items)
    all_names = [n for s in SPLIT_NAMES for n in splits[s]]
    assert len(all_names) == len(set(all_names)) == len(items)


def test_split_is_deterministic_and_order_independent() -> None:
    items = neu_like_items(per_class=50)
    shuffled = items.copy()
    random.Random(1).shuffle(shuffled)
    assert stratified_split(items, seed=42) == stratified_split(shuffled, seed=42)
    assert stratified_split(items, seed=42) != stratified_split(items, seed=43)


def test_background_images_form_their_own_stratum() -> None:
    items = [*neu_like_items(per_class=20), *((f"bg_{i}.jpg", None) for i in range(20))]
    splits = stratified_split(items)
    assert sum(n.startswith("bg_") for n in splits["test"]) == 3


@pytest.mark.parametrize("ratios", [(0.5, 0.5, 0.5), (1.2, -0.1, -0.1)])
def test_bad_ratios_are_rejected(ratios: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="ratios"):
        stratified_split(neu_like_items(per_class=2), ratios=ratios)


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        stratified_split([("a.jpg", 0), ("a.jpg", 1)])


def test_lists_roundtrip_with_lf_endings(tmp_path: Path) -> None:
    splits = stratified_split(neu_like_items(per_class=10))
    write_split_lists(splits, tmp_path)
    assert read_split_lists(tmp_path) == splits
    assert b"\r\n" not in (tmp_path / "train.txt").read_bytes()


def test_missing_list_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_split_lists(tmp_path)


def test_check_split_matches_reports_problems() -> None:
    splits = {"train": ["a", "b"], "val": ["b"], "test": ["ghost"]}
    problems = "\n".join(check_split_matches(splits, {"a", "b", "c"}))
    assert "b is in both train and val" in problems
    assert "not in dataset" in problems  # ghost
    assert "not in any list" in problems  # c
    assert check_split_matches({"train": ["a"], "val": [], "test": []}, {"a"}) == []
