"""Deterministic stratified train/val/test split and the committed split lists.

The lists in configs/splits/ are the source of truth once committed: the split algorithm only
runs with `prepare --make-split`. That way the split cannot change silently if Python's RNG,
the file order on disk or this code changes.
"""

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
DEFAULT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42


def stratified_split(
    items: Iterable[tuple[str, int | None]],
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Split (name, stratum) pairs into train/val/test, keeping each stratum's ratios.

    Within each stratum the names are sorted first, then shuffled with one seeded RNG, so the
    result does not depend on the input order. val and test sizes are rounded per stratum and
    train takes the remainder (300 images -> 210/45/45).

    Returns:
        {"train": [...], "val": [...], "test": [...]}, each list sorted.
    """
    if any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios must be non-negative and sum to 1, got {ratios}")

    groups: dict[int | None, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for name, stratum in items:
        if name in seen:
            raise ValueError(f"duplicate name {name!r}")
        seen.add(name)
        groups[stratum].append(name)

    rng = random.Random(seed)
    result: dict[str, list[str]] = {s: [] for s in SPLIT_NAMES}
    for stratum in sorted(groups, key=lambda k: -1 if k is None else k):
        names = sorted(groups[stratum])
        rng.shuffle(names)
        n_val = round(len(names) * ratios[1])
        n_test = round(len(names) * ratios[2])
        n_train = len(names) - n_val - n_test
        result["train"] += names[:n_train]
        result["val"] += names[n_train : n_train + n_val]
        result["test"] += names[n_train + n_val :]
    return {s: sorted(names) for s, names in result.items()}


def write_split_lists(splits: Mapping[str, list[str]], directory: Path) -> None:
    """Write one <split>.txt per split, one file name per line, LF line endings."""
    directory.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_NAMES:
        text = "".join(f"{name}\n" for name in sorted(splits[split]))
        (directory / f"{split}.txt").write_text(text, encoding="utf-8", newline="\n")


def read_split_lists(directory: Path) -> dict[str, list[str]]:
    """Read the lists written by write_split_lists (blank lines and '#' comments ignored).

    Raises:
        FileNotFoundError: if a list is missing.
    """
    splits: dict[str, list[str]] = {}
    for split in SPLIT_NAMES:
        lines = (directory / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        splits[split] = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    return splits


def check_split_matches(splits: Mapping[str, list[str]], names: set[str]) -> list[str]:
    """Return a list of problems (empty if OK) comparing split lists with the dataset's names."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    for split in SPLIT_NAMES:
        for name in splits[split]:
            if name in seen:
                problems.append(f"{name} is in both {seen[name]} and {split}")
            seen[name] = split
    missing_in_data = sorted(seen.keys() - names)
    missing_in_lists = sorted(names - seen.keys())
    if missing_in_data:
        problems.append(
            f"{len(missing_in_data)} listed files not in dataset, e.g. {missing_in_data[:3]}"
        )
    if missing_in_lists:
        problems.append(
            f"{len(missing_in_lists)} dataset files not in any list, e.g. {missing_in_lists[:3]}"
        )
    return problems
