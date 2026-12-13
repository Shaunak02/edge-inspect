"""export.py graph helpers on a tiny hand-built graph (CI), and the real exported model (local)."""

import json
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from edge_inspect.data.classes import CLASS_NAMES
from edge_inspect.evaluate import sha256_file
from edge_inspect.export import (
    check_contract,
    describe_io,
    fix_spatial_dims,
    num_anchors,
    opset_version,
)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_ONNX, MODEL_JSON = MODELS_DIR / "yolo11n.onnx", MODELS_DIR / "model.json"


def tiny_graph(
    *, input_name: str = "images", opset: int = 17, extra_op: str | None = None
) -> onnx.ModelProto:
    """images [batch, 3, height, width] -> Conv -> Reshape -> output0 [batch, 10, anchors].

    Shapes mimic Ultralytics' dynamic export; the arithmetic is not meant to match the dims.
    """
    weight = helper.make_tensor("w", TensorProto.FLOAT, [10, 3, 8, 8], [0.0] * (10 * 3 * 8 * 8))
    shape = helper.make_tensor("s", TensorProto.INT64, [3], [0, 10, -1])
    nodes = [
        helper.make_node("Conv", [input_name, "w"], ["c"], strides=[8, 8]),
        helper.make_node("Reshape", ["c", "s"], ["output0"]),
    ]
    if extra_op:
        nodes.append(helper.make_node(extra_op, ["output0"], ["extra"]))
    graph = helper.make_graph(
        nodes,
        "tiny",
        [
            helper.make_tensor_value_info(
                input_name, TensorProto.FLOAT, ["batch", 3, "height", "width"]
            )
        ],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch", 10, "anchors"])],
        initializer=[weight, shape],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def contract(model: onnx.ModelProto) -> list[str]:
    return check_contract(model, imgsz=256, num_classes=len(CLASS_NAMES), opset=17)


def test_num_anchors() -> None:
    assert num_anchors(256) == 32 * 32 + 16 * 16 + 8 * 8 == 1344
    assert num_anchors(288) == 1701
    assert num_anchors(640) == 8400
    with pytest.raises(ValueError, match="stride"):
        num_anchors(250)


def test_dynamic_hw_violates_contract_until_fixed() -> None:
    model = tiny_graph()
    assert any("inputs" in p for p in contract(model))
    fix_spatial_dims(model, 256, num_anchors(256))
    assert contract(model) == []
    assert describe_io(model) == {
        "inputs": [{"name": "images", "shape": ["batch", 3, 256, 256], "dtype": "float32"}],
        "outputs": [{"name": "output0", "shape": ["batch", 10, 1344], "dtype": "float32"}],
    }


def fixed(model: onnx.ModelProto) -> onnx.ModelProto:
    fix_spatial_dims(model, 256, 1344)
    return model


def test_contract_rejects_nms_in_graph() -> None:
    problems = contract(fixed(tiny_graph(extra_op="NonMaxSuppression")))
    assert problems == ["graph contains ['NonMaxSuppression']: NMS must not be in the graph"]


def test_contract_rejects_wrong_opset_and_input_name() -> None:
    assert opset_version(tiny_graph(opset=19)) == 19
    assert contract(fixed(tiny_graph(opset=19))) == ["opset 19 != 17"]
    problems = contract(fixed(tiny_graph(input_name="input")))
    assert len(problems) == 1
    assert "'input'" in problems[0]


@pytest.mark.needs_model
def test_exported_model_meets_contract_and_matches_manifest() -> None:
    model = onnx.load(str(MODEL_ONNX))
    onnx.checker.check_model(model, full_check=True)
    assert check_contract(model, imgsz=288, num_classes=len(CLASS_NAMES), opset=17) == []
    manifest = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    assert manifest["onnx"]["sha256"] == sha256_file(MODEL_ONNX)
    assert manifest["opset"] == 17
    assert manifest["input"]["shape"] == ["batch", 3, 288, 288]
    assert manifest["output"]["shape"] == ["batch", 10, 1701]  # 36^2 + 18^2 + 9^2
    assert manifest["preprocess"]["border"] == 16
    assert manifest["class_names"] == list(CLASS_NAMES)
    assert manifest["nms_in_graph"] is False
