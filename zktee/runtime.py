"""Fixed NumPy reference interpreter. No model-property policy checker lives here."""

import math

import numpy as np

from .ir import require


def attention(q, k, v, heads, kv_heads, out):
    t, width = q.shape
    d = width // heads
    qh = q.reshape(t, heads, d).transpose(1, 0, 2)
    kh = k.reshape(t, kv_heads, d).transpose(1, 0, 2)
    vh = v.reshape(t, kv_heads, d).transpose(1, 0, 2)
    group = heads // kv_heads
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    target = out.reshape(t, heads, d)
    for h in range(heads):
        scores = (qh[h] @ kh[h // group].T) / np.float32(math.sqrt(d))
        scores[mask] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        target[:, h, :] = scores @ vh[h // group]


def execute(manifest, weights, tokens):
    ir, plan = manifest["ir"], manifest["plan"]
    require(isinstance(tokens, np.ndarray) and tokens.dtype == np.dtype("int64")
            and list(tokens.shape) == ir["input"]["shape"], "request must match fixed int64 token shape")
    # One explicit arena for declared intermediate/output payloads. NumPy/BLAS scratch is excluded.
    arena = np.empty(plan["arena_bytes"], dtype=np.uint8)
    values = {**weights, "tokens": tokens}
    observed_peak = 0
    live = {"tokens": tokens.nbytes}
    last = {}
    for i, node in enumerate(ir["instructions"]):
        for arg in node["args"]:
            last[arg] = i
    last[ir["output"]] = len(ir["instructions"])
    for i, node in enumerate(ir["instructions"]):
        for key in list(live):
            if last.get(key, -1) < i:
                live.pop(key)
                if key != "tokens":
                    values.pop(key, None)
        placement = plan["placements"][node["id"]]
        out = np.ndarray(tuple(node["shape"]), dtype=np.float32, buffer=arena, offset=placement["offset"])
        args = [values[a] for a in node["args"]]
        op = node["op"]
        if op == "embedding":
            ids, table = args
            require((ids >= 0).all() and (ids < table.shape[0]).all(), "token id out of vocabulary")
            np.take(table, ids, axis=0, out=out)
        elif op == "matmul":
            np.matmul(*args, out=out)
        elif op == "add":
            np.add(*args, out=out)
        elif op == "mul":
            np.multiply(*args, out=out)
        elif op == "silu":
            # Stable logistic, with temporary buffers outside the declared tensor arena.
            x = args[0]
            z = np.exp(-np.abs(x))
            sigmoid = np.where(x >= 0, 1 / (1 + z), z / (1 + z))
            np.multiply(x, sigmoid, out=out)
        elif op == "rms_norm":
            x, scale = args
            inv = np.reciprocal(np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + np.float32(node["attrs"]["eps"])))
            np.multiply(x, inv, out=out)
            np.multiply(out, scale, out=out)
        elif op == "causal_attention":
            attention(*args, **node["attrs"], out=out)
        else:
            raise AssertionError("validated instruction has no backend implementation")
        require(np.isfinite(out).all(), "non-finite inference output")
        values[node["id"]] = out
        live[node["id"]] = out.nbytes
        observed_peak = max(observed_peak, sum(live.values()))
    # The returned copy is outside the planned arena and is not included in its accounting.
    return values[ir["output"]].copy(), {
        "tensor_arena_bytes": arena.nbytes, "observed_live_tensor_bytes": observed_peak,
        "scope": "declared tensors only; excludes scratch, output copy, weights and physical device usage"}
