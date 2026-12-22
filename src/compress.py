"""Store the weights of an ONNX model in 4 bits, so a browser can download it.

Only the file changes: ONNX Runtime turns the weights back into larger numbers when it runs the model. Accuracy is measured
on the compressed file itself (src/evaluate101.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BLOCK = 32  # weights that share one scale
SMALL = 4096  # weights with fewer numbers than this stay as they are; they save almost nothing
SCALES = np.linspace(0.75, 1, 11)  # shares of the largest weight tried as the scale of a block


def four_bits(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(whole numbers from -8 to 7, scale per block) with the least squared error, for blocks along the first axis."""
    rows, cols = w.shape
    blocks = np.pad(w, ((0, -rows % BLOCK), (0, 0))).reshape(-1, BLOCK, cols)
    largest = np.take_along_axis(blocks, np.abs(blocks).argmax(1)[:, None], 1)
    error, scale, whole = np.full(largest.shape, np.inf), np.ones_like(largest), np.zeros_like(blocks)
    for share in SCALES:
        s = (largest * share / -8).astype(np.float16).astype(np.float32)  # scales are stored in 16 bits
        s[s == 0] = 1
        q = np.clip(np.round(blocks / s), -8, 7)
        e = ((q * s - blocks) ** 2).sum(1, keepdims=True)
        better = e < error
        error, scale, whole = np.where(better, e, error), np.where(better, s, scale), np.where(better, q, whole)
    return whole.reshape(-1, cols)[:rows].astype(np.int8), scale[:, 0].astype(np.float16)


def eight_bits(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(whole numbers from -127 to 127, scale per output channel) for a convolution."""
    scale = np.abs(w).reshape(len(w), -1).max(1) / 127
    scale[scale == 0] = 1
    return np.round(w / scale.reshape(-1, *[1] * (w.ndim - 1))).astype(np.int8), scale.astype(np.float32)


def _pack(name: str, q: np.ndarray) -> onnx.TensorProto:
    """Two 4-bit numbers per byte, the first one in the low half."""
    half = (q.reshape(-1) & 15).astype(np.uint8)
    half = np.append(half, np.zeros(half.size % 2, np.uint8))
    return helper.make_tensor(name, TensorProto.INT4, q.shape, (half[::2] | half[1::2] << 4).tobytes(), raw=True)


def store_4bit(src: str | Path, dst: str | Path) -> None:
    """Compress a file written by classify.store_half: matrices to 4 bits, convolutions to 8, the rest stays in 16."""
    model = onnx.load(str(src))
    graph = model.graph
    stored = {w.name: w for w in graph.initializer}
    used_by = {name: node.op_type for node in graph.node for name in node.input}
    nodes = []
    for node in graph.node:
        w = stored.get(node.input[0]) if node.op_type == "Cast" else None
        if w is None or np.prod(w.dims) < SMALL:
            nodes.append(node)
            continue
        out, full = node.output[0], numpy_helper.to_array(w).astype(np.float32)
        graph.initializer.remove(w)
        if used_by[out] == "MatMul" and full.ndim == 2:
            q, scale = four_bits(full)
            graph.initializer.extend([_pack(f"{out}_q", q), numpy_helper.from_array(scale, f"{out}_s16")])
            nodes += [helper.make_node("Cast", [f"{out}_s16"], [f"{out}_s"], to=TensorProto.FLOAT),
                      helper.make_node("DequantizeLinear", [f"{out}_q", f"{out}_s"], [out], axis=0, block_size=BLOCK)]
        else:
            q, scale = eight_bits(full) if used_by[out] == "Conv" else (x.T for x in eight_bits(full.T))
            graph.initializer.extend([numpy_helper.from_array(np.ascontiguousarray(q), f"{out}_q"),
                                      numpy_helper.from_array(scale, f"{out}_s")])
            nodes.append(helper.make_node("DequantizeLinear", [f"{out}_q", f"{out}_s"], [out],
                                          axis=0 if used_by[out] == "Conv" else 1))
    del graph.node[:]
    graph.node.extend(nodes)
    model.opset_import[0].version = 21  # the first version with 4-bit weights in blocks
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
