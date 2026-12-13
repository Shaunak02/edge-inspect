"""Model runners with one interface: [N, 3, S, S] float32 -> [N, 4 + nc, A] float32 (NumPy).

    onnx_runner(path, threads)  ONNX Runtime CPU (needs the [export] extra)
    torch_runner(weights, threads)  PyTorch CPU via Ultralytics' AutoBackend, fused, i.e. exactly
                                    what YOLO(weights).predict runs (needs the [train] extra)

Imports are lazy so this module loads without either extra.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
Runner = Callable[[F32], F32]


def onnx_runner(path: Path, threads: int | None = None) -> Runner:
    """ONNX Runtime on CPU: all graph optimizations, sequential execution.

    threads sets intra-op threads (None: ORT's default, one per physical core).
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if threads is not None:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def run(x: F32) -> F32:
        return np.asarray(session.run(None, {input_name: x})[0], dtype=np.float32)

    return run


def torch_runner(weights: Path, threads: int | None = None) -> Runner:
    """PyTorch on CPU through AutoBackend (Conv+BN fused, float32, eval, inference_mode).

    torch's thread count is process-wide, and AutoBackend resets it (Ultralytics' select_device
    sets its own default), so it is set after the backend is created.
    """
    import torch
    from ultralytics.nn.autobackend import AutoBackend

    backend = AutoBackend(str(weights), device=torch.device("cpu"), fuse=True, verbose=False)
    backend.eval()
    if threads is not None:
        torch.set_num_threads(threads)

    def run(x: F32) -> F32:
        with torch.inference_mode():
            y = backend(torch.from_numpy(x))
        y0 = y[0] if isinstance(y, list | tuple) else y
        return np.asarray(y0.numpy(), dtype=np.float32)

    return run
