"""Skip markers for tests that need local artefacts which CI never has.

    @pytest.mark.needs_ultralytics  ultralytics + torch installed ([train] extra)
    @pytest.mark.needs_model        models/yolo11n.onnx and models/model.json (export.py output)
    @pytest.mark.needs_data         data/neu_det prepared (NEU-DET is never committed)

Each test is skipped with the reason when its requirement is missing, so CI stays green and a
local `pytest -ra` lists exactly what did not run.
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ONNX = REPO_ROOT / "models" / "yolo11n.onnx"
MODEL_JSON = REPO_ROOT / "models" / "model.json"
DATA_DIR = REPO_ROOT / "data" / "neu_det"


def _missing(marker: str) -> str | None:
    """Why a marker's requirement is not met, or None if it is."""
    if marker == "needs_ultralytics":
        if importlib.util.find_spec("ultralytics") is None:
            return 'ultralytics not installed (pip install -e ".[train]")'
    elif marker == "needs_model":
        if not (MODEL_ONNX.is_file() and MODEL_JSON.is_file()):
            return "models/yolo11n.onnx not exported (python -m edge_inspect.export)"
    elif marker == "needs_data" and not (DATA_DIR / "neu_det.yaml").is_file():
        return "data/neu_det not prepared (python -m edge_inspect.data.prepare)"
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for marker in ("needs_ultralytics", "needs_model", "needs_data"):
            if item.get_closest_marker(marker) and (reason := _missing(marker)):
                item.add_marker(pytest.mark.skip(reason=reason))
                break
