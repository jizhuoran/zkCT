"""Offline predicates over the exact executable IR; never called by the executor."""

from .ir import live_ids, make_plan, nbytes, require, validate

ANALYZER = "zktee/static-dense-decoder/v1"


def decoder_structure(ir):
    """Recognize graph edges of embedding -> repeated attention/SwiGLU blocks -> logits.

    Source labels or config declarations are deliberately not used as evidence.
    This proves syntactic dataflow, not that weights or arithmetic are necessary.
    """
    nodes = {n["id"]: n for n in ir["instructions"]}
    weights = {w["id"] for w in ir["weights"]}

    def node(ident, op):
        require(ident in nodes and nodes[ident]["op"] == op, f"decoder topology expected {op}")
        return nodes[ident]

    def mm(ident):
        n = node(ident, "matmul")
        require(n["args"][1] in weights, "decoder projections must directly use registered weights")
        return n["args"][0]

    def norm(ident, expected=None):
        n = node(ident, "rms_norm")
        require(n["args"][1] in weights, "normalization scale must be a weight")
        if expected is not None:
            require(n["args"][0] == expected, "normalization input is disconnected")
        return n["args"][0]

    head = node(ir["output"], "matmul")
    tail = norm(mm(ir["output"]))
    blocks = []
    while tail in nodes and nodes[tail]["op"] == "add":
        residual, down = node(tail, "add")["args"]
        product = node(mm(down), "mul")
        gate = node(product["args"][0], "silu")["args"][0]
        gate_input, up_input = mm(gate), mm(product["args"][1])
        require(gate_input == up_input, "SwiGLU projections must share a normalized input")
        norm(gate_input, residual)

        before, projected = node(residual, "add")["args"]
        attention = node(mm(projected), "causal_attention")
        q, k, v = attention["args"]
        normalized = mm(q)
        require(mm(k) == mm(v) == normalized, "Q/K/V must share a normalized input")
        norm(normalized, before)
        require(nodes[q]["shape"] == nodes[normalized]["shape"], "query width must equal hidden width")
        blocks.append({"heads": attention["attrs"]["heads"], "kv_heads": attention["attrs"]["kv_heads"],
                       "hidden_width": nodes[q]["shape"][1], "mlp_width": nodes[gate]["shape"][1]})
        tail = before
    embed = node(tail, "embedding")
    require(embed["args"][0] == "tokens" and embed["args"][1] in weights, "decoder must use input token embeddings")
    require(blocks, "at least one decoder block is required")
    weight_map = {w["id"]: w for w in ir["weights"]}
    require(head["shape"][1] == weight_map[embed["args"][1]]["shape"][0], "output vocabulary mismatch")
    return {"family": "dense-gqa-swiglu-decoder", "layers": len(blocks), "blocks": list(reversed(blocks))}


def analyze(ir):
    types = validate(ir)
    live = live_ids(ir)
    macs = 0
    breakdown = {"matmul": 0, "dense_attention": 0}
    for node in ir["instructions"]:
        if node["id"] not in live:
            continue
        if node["op"] == "matmul":
            m, k = types[node["args"][0]][0]
            n = types[node["args"][1]][0][1]
            breakdown["matmul"] += m * k * n
        elif node["op"] == "causal_attention":
            t, width = node["shape"]
            # QK^T and P*V are dense, including entries later masked by causality.
            breakdown["dense_attention"] += 2 * t * t * width
    macs = sum(breakdown.values())
    return {"analyzer": ANALYZER, "logical_macs": macs, "mac_breakdown": breakdown,
            "referenced_weight_bytes": sum(nbytes(types[w["id"]]) for w in ir["weights"] if w["id"] in live),
            "reachable_instructions": sum(n["id"] in live for n in ir["instructions"]),
            "dead_instructions": sum(n["id"] not in live for n in ir["instructions"]),
            "input_tokens": ir["input"]["shape"][0],
            "tensor_plan": make_plan(ir)}


def check_policy(ir, policy):
    require(isinstance(policy, dict), "policy must be an object")
    known = {"schema", "family", "input_tokens", "min_decoder_layers", "min_logical_macs",
             "max_logical_macs", "min_referenced_weight_bytes", "max_tensor_arena_bytes", "reject_dead_code"}
    require(set(policy) <= known and {"schema", "family", "input_tokens"} <= set(policy), "invalid policy fields")
    require(policy["schema"] == "zktee/policy/v1" and policy["family"] == "dense-gqa-swiglu-decoder", "unknown policy")
    for key in known - {"schema", "family", "reject_dead_code"}:
        if key in policy:
            require(type(policy[key]) is int and 0 <= policy[key] < 2**64, f"invalid threshold {key}")
    require(type(policy.get("reject_dead_code", True)) is bool, "reject_dead_code must be boolean")
    report = analyze(ir)
    structure = decoder_structure(ir)
    require(report["input_tokens"] == policy["input_tokens"], "policy input length mismatch")
    for field, measured in (("min_decoder_layers", structure["layers"]),
                            ("min_logical_macs", report["logical_macs"]),
                            ("min_referenced_weight_bytes", report["referenced_weight_bytes"])):
        require(measured >= policy.get(field, 0), f"policy failed: {field}")
    require(report["logical_macs"] <= policy.get("max_logical_macs", 2**64 - 1), "policy failed: max_logical_macs")
    require(report["tensor_plan"]["arena_bytes"] <= policy.get("max_tensor_arena_bytes", 2**63), "tensor arena exceeds policy")
    if policy.get("reject_dead_code", True):
        require(report["dead_instructions"] == 0, "dead instructions cannot support a resource claim")
    return {**report, "structure": structure}


def kv_payload_bytes(layers, kv_heads, head_dim, tokens, bytes_per_element=2, batch=1):
    """Logical K+V payload only. No claim about physical HBM or reserved pools."""
    values = (layers, kv_heads, head_dim, tokens, bytes_per_element, batch)
    require(all(type(v) is int and v > 0 for v in values), "invalid KV dimensions")
    return 2 * layers * batch * kv_heads * head_dim * tokens * bytes_per_element
