"""Typed, fixed-shape tensor ABI. These checks are loader safety, not policy checks."""

import math

from .common import ValidationError

ABI = "zktee/numpy-f32-dense-attention/v1"
MAX_ELEMENTS = 100_000_000
MAX_INSTRUCTIONS = 20_000
MAX_BUNDLE_BYTES = 512 * 1024**2


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def shape_tuple(shape):
    require(isinstance(shape, (list, tuple)) and 1 <= len(shape) <= 2, "rank must be 1 or 2")
    require(all(type(x) is int and x > 0 for x in shape), "shape must contain positive integers")
    require(math.prod(shape) <= MAX_ELEMENTS, "tensor exceeds element limit")
    return tuple(shape)


def infer(op, arguments, attrs, *, max_attention_elements=MAX_ELEMENTS):
    """Return (shape, dtype) for a whitelisted operation."""
    require(isinstance(attrs, dict), "attributes must be an object")
    sizes = {"embedding": 2, "matmul": 2, "add": 2, "mul": 2,
             "silu": 1, "rms_norm": 2, "causal_attention": 3}
    require(op in sizes and len(arguments) == sizes[op], "unsupported operation or arity")
    allowed = {"rms_norm": {"eps"}, "causal_attention": {"heads", "kv_heads"}}.get(op, set())
    require(set(attrs) == allowed, f"invalid attributes for {op}")
    shapes = [s for s, _ in arguments]
    dtypes = [d for _, d in arguments]
    if op == "embedding":
        require(dtypes == ["int64", "float32"] and len(shapes[0]) == 1 and len(shapes[1]) == 2,
                "embedding requires token ids and a weight matrix")
        return (shapes[0][0], shapes[1][1]), "float32"
    require(all(t == "float32" for t in dtypes), "operator requires float32 tensors")
    if op == "matmul":
        require(all(len(s) == 2 for s in shapes) and shapes[0][1] == shapes[1][0], "matmul shape mismatch")
        return (shapes[0][0], shapes[1][1]), "float32"
    if op in ("add", "mul"):
        require(shapes[0] == shapes[1], "broadcasting is not supported")
    elif op == "rms_norm":
        require(len(shapes[0]) == 2 and shapes[1] == (shapes[0][-1],), "RMSNorm shape mismatch")
        require(type(attrs["eps"]) in (int, float) and math.isfinite(attrs["eps"]) and 0 < attrs["eps"] <= 1,
                "invalid RMSNorm epsilon")
    elif op == "causal_attention":
        h, kh = attrs["heads"], attrs["kv_heads"]
        require(type(h) is int and type(kh) is int and 0 < kh <= h and h % kh == 0, "invalid GQA heads")
        require(all(len(s) == 2 for s in shapes), "attention requires matrices")
        t, d = shapes[0]
        require(d % h == 0 and shapes[1] == shapes[2] == (t, d // h * kh), "attention shape mismatch")
        require(t * t * h <= max_attention_elements, "dense attention workspace exceeds prototype limit")
    return shapes[0], "float32"


def validate(ir):
    require(isinstance(ir, dict) and set(ir) == {"schema", "abi", "input", "weights", "instructions", "output"},
            "invalid IR fields")
    require(ir["schema"] == "zktee/ir/v1" and ir["abi"] == ABI, "unsupported IR ABI")
    inp = ir["input"]
    require(isinstance(inp, dict), "invalid input metadata")
    require(inp == {"id": "tokens", "shape": inp.get("shape"), "dtype": "int64"}, "invalid input")
    types = {"tokens": (shape_tuple(inp["shape"]), "int64")}
    require(len(types["tokens"][0]) == 1, "only one fixed token sequence is supported")
    require(isinstance(ir["weights"], list) and isinstance(ir["instructions"], list), "invalid IR lists")
    require(len(ir["weights"]) <= MAX_INSTRUCTIONS, "weight descriptor limit exceeded")
    for w in ir["weights"]:
        require(set(w) == {"id", "path", "shape", "dtype"} and w["dtype"] == "float32", "invalid weight metadata")
        require(isinstance(w["id"], str) and w["id"].startswith("w") and w["id"] not in types, "invalid weight id")
        require(isinstance(w["path"], str), "invalid weight path")
        types[w["id"]] = (shape_tuple(w["shape"]), "float32")
    require(sum(nbytes(types[w["id"]]) for w in ir["weights"]) <= MAX_BUNDLE_BYTES,
            "weight payload exceeds prototype limit")
    require(len(ir["instructions"]) <= MAX_INSTRUCTIONS, "instruction limit exceeded")
    for index, node in enumerate(ir["instructions"]):
        require(set(node) == {"id", "op", "args", "attrs", "shape", "dtype"}, "invalid instruction fields")
        require(node["id"] == f"t{index}" and node["id"] not in types, "noncanonical instruction id")
        require(isinstance(node["args"], list) and all(a in types for a in node["args"]), "undefined input")
        result = infer(node["op"], [types[a] for a in node["args"]], node["attrs"])
        require(result == (shape_tuple(node["shape"]), node["dtype"]), "declared shape/dtype mismatch")
        types[node["id"]] = result
    require(ir["output"] in types and types[ir["output"]][1] == "float32", "invalid output")
    return types


def live_ids(ir):
    needed = {ir["output"]}
    for node in reversed(ir["instructions"]):
        if node["id"] in needed:
            needed.update(node["args"])
    return needed


def nbytes(typ):
    shape, dtype = typ
    return math.prod(shape) * {"float32": 4, "int64": 8}[dtype]


def make_plan(ir):
    """Deterministic interval allocator for output tensors, excluding operator scratch."""
    types = validate(ir)
    last = {key: -1 for key in types}
    for i, node in enumerate(ir["instructions"]):
        for arg in node["args"]:
            last[arg] = i
    last[ir["output"]] = len(ir["instructions"])
    active, free, placements = {}, [], {}
    arena = peak = 0
    input_bytes = nbytes(types["tokens"])
    for i, node in enumerate(ir["instructions"]):
        for key in list(active):
            if last[key] < i:
                free.append(active.pop(key))
        # Coalesce free regions before deterministic first-fit allocation.
        merged = []
        for off, size in sorted(free):
            if merged and merged[-1][0] + merged[-1][1] == off:
                merged[-1] = (merged[-1][0], merged[-1][1] + size)
            else:
                merged.append((off, size))
        free = merged
        payload = nbytes(types[node["id"]])
        size = (payload + 63) // 64 * 64
        off = arena
        for j, (candidate, available) in enumerate(free):
            if available >= size:
                off = candidate
                free.pop(j)
                if available > size:
                    free.append((candidate + size, available - size))
                break
        else:
            arena += size
        require(arena <= MAX_BUNDLE_BYTES, "tensor arena exceeds prototype limit")
        active[node["id"]] = (off, size)
        placements[node["id"]] = {"offset": off, "size": payload}
        live_payload = sum(nbytes(types[key]) for key in active)
        if last["tokens"] >= i:
            live_payload += input_bytes
        peak = max(peak, live_payload)
    return {"schema": "zktee/tensor-arena/v1", "alignment": 64, "arena_bytes": arena,
            "peak_live_tensor_bytes": peak, "placements": placements,
            "excludes": ["weights", "operator_scratch", "backend_workspace", "allocator_metadata", "device_memory"]}
