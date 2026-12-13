"""NEU-DET class names.

The order of CLASS_NAMES defines the YOLO class ids (0..5). It must never change once a model has
been trained, and it must match configs/neu_det.yaml (a test checks this).
"""

import re

CLASS_NAMES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)


def _key(name: str) -> str:
    """Normalise a name so spelling variants match ("Rolled-in scale" == "rolled-in_scale")."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_ID_BY_KEY: dict[str, int] = {_key(name): i for i, name in enumerate(CLASS_NAMES)}


def class_id(name: str) -> int | None:
    """Return the class id for a VOC <name>, or None if it is not a NEU-DET class.

    Tolerates differences in case, spaces, '-' and '_'.
    """
    return _ID_BY_KEY.get(_key(name))
