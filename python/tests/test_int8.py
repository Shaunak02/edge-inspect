"""int8.py: calibration image choice, excluded layers and quantization of a tiny Conv graph (CI),
and the real model (local)."""

from pathlib import Path

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from edge_inspect.int8 import calibration_images, default_exclude, main, quantize

ort = pytest.importorskip("onnxruntime")
REPO = Path(__file__).resolve().parents[2]


def conv_graph() -> onnx.ModelProto:
    """Two 3x3 convolutions on a [N, 3, 8, 8] input, named like the export's layers."""
    rng = np.random.default_rng(0)
    w1 = numpy_helper.from_array(rng.normal(0, 0.3, (4, 3, 3, 3)).astype(np.float32), "w1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.3, (2, 4, 3, 3)).astype(np.float32), "w2")
    graph = helper.make_graph(
        [
            helper.make_node(
                "Conv",
                ["images", "w1"],
                ["a"],
                name="/model.0/conv/Conv",
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
            helper.make_node(
                "Conv",
                ["a", "w2"],
                ["output0"],
                name="/model.5/conv/Conv",
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
        ],
        "convs",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 8, 8])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch", 2, 8, 8])],
        initializer=[w1, w2],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_calibration_images_are_spread_over_the_train_split(tmp_path: Path) -> None:
    train = tmp_path / "images" / "train"
    train.mkdir(parents=True)
    for i in range(10):
        (train / f"img_{i}.jpg").write_bytes(b"")
    picks = calibration_images(tmp_path, 4)
    assert [p.name for p in picks] == ["img_0.jpg", "img_3.jpg", "img_6.jpg", "img_9.jpg"]
    with pytest.raises(ValueError, match="need 11 calibration images"):
        calibration_images(tmp_path, 11)


def test_default_exclude() -> None:
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["a"], name="/model.0/conv/Conv"),
        helper.make_node("Conv", ["a", "w"], ["b"], name="/model.2/m.0/cv1/conv/Conv"),
        helper.make_node("Conv", ["b", "w"], ["c"], name="/model.3/conv/Conv"),
        helper.make_node("Sigmoid", ["c"], ["d"], name="/model.1/act/Sigmoid"),
        helper.make_node("MatMul", ["d", "d"], ["e"], name="/model.10/m/m.0/attn/MatMul"),
        helper.make_node("Conv", ["e", "w"], ["f"], name="/model.23/dfl/conv/Conv"),
        helper.make_node("Conv", ["f", "w"], ["g"], name="/model.23/cv3.1/cv3.1.2/Conv"),
        helper.make_node("Conv", ["g", "w"], ["h"], name="/model.23/cv3.0/cv3.0.2/Conv"),
    ]
    model = helper.make_model(helper.make_graph(nodes, "g", [], []))
    assert default_exclude(model) == [
        "/model.0/conv/Conv",
        "/model.2/m.0/cv1/conv/Conv",
        "/model.10/m/m.0/attn/MatMul",
        "/model.23/dfl/conv/Conv",
        "/model.23/cv3.1/cv3.1.2/Conv",
    ]


def node_inputs(model: onnx.ModelProto, name: str) -> list[str]:
    return list(next(n for n in model.graph.node if n.name == name).input)


def test_quantize_writes_symmetric_qdq_and_keeps_excluded_layers(tmp_path: Path) -> None:
    source = tmp_path / "convs.onnx"
    onnx.save(conv_graph(), str(source))
    rng = np.random.default_rng(1)
    inputs = [rng.uniform(0, 1, (1, 3, 8, 8)).astype(np.float32) for _ in range(8)]
    out = tmp_path / "convs.int8.onnx"
    quantize(source, out, inputs, "minmax", ["/model.0/conv/Conv"])

    model = onnx.load(str(out))
    ops = [n.op_type for n in model.graph.node]
    assert "QuantizeLinear" in ops
    assert "DequantizeLinear" in ops
    # The excluded convolution still reads the float input and its float weight directly.
    assert node_inputs(model, "/model.0/conv/Conv")[:2] == ["images", "w1"]
    # Zero points are 0 (symmetric) and int8, as TensorRT requires.
    zero_points = [
        numpy_helper.to_array(t) for t in model.graph.initializer if t.name.endswith("zero_point")
    ]
    assert zero_points
    assert all(z.dtype == np.int8 and not z.any() for z in zero_points)
    # Biases are not quantized: no int32 tensors.
    assert all(t.data_type != TensorProto.INT32 for t in model.graph.initializer)

    session = ort.InferenceSession(str(out))
    reference = ort.InferenceSession(str(source))
    x = inputs[0]
    y, y_ref = session.run(None, {"images": x})[0], reference.run(None, {"images": x})[0]
    assert np.abs(y - y_ref).max() < 0.1 * np.abs(y_ref).max()  # close, but rounded


def test_asymmetric_uses_uint8_activations(tmp_path: Path) -> None:
    source = tmp_path / "convs.onnx"
    onnx.save(conv_graph(), str(source))
    rng = np.random.default_rng(1)
    inputs = [rng.uniform(0, 1, (1, 3, 8, 8)).astype(np.float32) for _ in range(8)]
    out = tmp_path / "convs.int8-asym.onnx"
    quantize(source, out, inputs, "minmax", [], asymmetric=True)
    types = {
        numpy_helper.to_array(t).dtype
        for t in onnx.load(str(out)).graph.initializer
        if t.name.endswith("zero_point")
    }
    assert types == {np.dtype(np.uint8), np.dtype(np.int8)}  # activations uint8, weights int8


def test_unknown_excluded_node_is_a_usage_error(tmp_path: Path) -> None:
    source = tmp_path / "convs.onnx"
    onnx.save(conv_graph(), str(source))
    assert main(["--onnx", str(source), "--exclude", "/no/such/node"]) == 2


def test_missing_model_is_a_usage_error(tmp_path: Path) -> None:
    assert main(["--onnx", str(tmp_path / "missing.onnx")]) == 2


@pytest.mark.needs_model
@pytest.mark.needs_data
def test_real_model_keeps_ten_layers_in_fp32() -> None:
    model = onnx.load(str(REPO / "models" / "yolo11n.onnx"))
    excluded = default_exclude(model)
    assert len(excluded) == 10
    convs = [n for n in model.graph.node if n.op_type in ("Conv", "MatMul")]
    assert len(convs) == 90


@pytest.mark.needs_data
def test_calibration_uses_real_train_images() -> None:
    picks = calibration_images(REPO / "data" / "neu_det", 256)
    assert len(set(picks)) == 256
    assert all(p.parent.name == "train" for p in picks)
    assert cv2.imread(str(picks[0])) is not None
