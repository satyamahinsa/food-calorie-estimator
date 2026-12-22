"""The 4-bit file is smaller and gives nearly the same output."""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from src import classify as cl
from src import compress


def test_four_bits_stay_close_and_in_range():
    w = np.random.default_rng(0).normal(size=(70, 5)).astype(np.float32)  # 70 is not a multiple of the block size
    w[:32, 0] = 0  # an empty block must not divide by zero
    q, scale = compress.four_bits(w)
    back = q * np.repeat(scale.astype(np.float32), compress.BLOCK, 0)[:70]
    assert q.shape == w.shape and scale.shape == (3, 5) and q.min() >= -8 and q.max() <= 7
    assert (back[:32, 0] == 0).all() and np.abs(back - w).max() < 0.35


def test_compressed_model_is_smaller_and_gives_nearly_the_same_output(tmp_path):
    rng = np.random.default_rng(0)
    conv = rng.normal(size=(32, 16, 3, 3)).astype(np.float16).astype(np.float32)
    matrix = rng.normal(size=(33, 151)).astype(np.float16).astype(np.float32)  # odd sizes: the last byte is half used
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16, 3, 35])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 32, 1, 151])
    nodes = [helper.make_node("Conv", ["x", "conv"], ["h"]), helper.make_node("MatMul", ["h", "matrix"], ["y"])]
    weights = [numpy_helper.from_array(conv, "conv"), numpy_helper.from_array(matrix, "matrix")]
    graph = helper.make_graph(nodes, "g", [x], [y], weights)
    half, small = tmp_path / "half.onnx", tmp_path / "small.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(half))
    cl.store_half(half)
    compress.store_4bit(half, small)

    photo = {"x": rng.normal(size=(1, 16, 3, 35)).astype(np.float32)}
    before, after = (ort.InferenceSession(str(p)).run(None, photo)[0] for p in (half, small))
    types = {w.name: w.data_type for w in onnx.load(str(small)).graph.initializer}
    assert types["conv_q"] == TensorProto.INT8 and types["matrix_q"] == TensorProto.INT4
    assert small.stat().st_size < 0.6 * half.stat().st_size
    assert np.corrcoef(before.ravel(), after.ravel())[0, 1] > 0.99
