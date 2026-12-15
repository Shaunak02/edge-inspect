"""fp16.py on a tiny graph (CI) and on the real exported model (local)."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from edge_inspect.fp16 import main, sort_nodes, to_fp16

MODEL_ONNX = Path(__file__).resolve().parents[2] / "models" / "yolo11n.onnx"

ort = pytest.importorskip("onnxruntime")


def tiny_graph() -> onnx.ModelProto:
    """y = relu(x * w) with a float32 weight."""
    weight = numpy_helper.from_array(np.full((1, 4), 1.5, dtype=np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "w"], ["m"]), helper.make_node("Relu", ["m"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])],
        initializer=[weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_weights_are_fp16_and_io_stays_float32() -> None:
    model = tiny_graph()
    converted = to_fp16(model)
    assert [t.data_type for t in converted.graph.initializer] == [TensorProto.FLOAT16]
    for value in (converted.graph.input[0], converted.graph.output[0]):
        assert value.type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.initializer[0].data_type == TensorProto.FLOAT  # argument unchanged

    session = ort.InferenceSession(converted.SerializeToString())
    x = np.array([[-1.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    np.testing.assert_allclose(session.run(None, {"x": x})[0], [[0.0, 0.0, 1.5, 3.0]])


def test_sort_nodes() -> None:
    model = tiny_graph()
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(reversed(nodes))
    sort_nodes(model)
    assert [n.op_type for n in model.graph.node] == ["Mul", "Relu"]
    model.graph.node[0].input[0] = "undefined"
    with pytest.raises(ValueError, match="undefined input"):
        sort_nodes(model)


def test_missing_model_is_a_usage_error(tmp_path: Path) -> None:
    assert main(["--onnx", str(tmp_path / "missing.onnx")]) == 2


@pytest.mark.needs_model
@pytest.mark.skipif(not MODEL_ONNX.is_file(), reason="models/yolo11n.onnx not exported")
def test_real_model_keeps_the_contract(tmp_path: Path) -> None:
    out = tmp_path / "fp16.onnx"
    assert main(["--onnx", str(MODEL_ONNX), "--out", str(out)]) == 0
    assert out.stat().st_size < 0.6 * MODEL_ONNX.stat().st_size
