"""Static Ling-1T prefill. Compile shapes only, with no remote Python execution."""

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from zktee.ir import infer, require
from .program import Model, OPS, ShapeCompiler

REVISION = "9fd8c406bbd60bdad34dcd8be6af6f1896d7e8da"
DOMAIN = b"zktee/ling-moe-ir/v1\0"
SOURCE = Path(__file__).with_name("ling_decoder.py").read_text()
CODES = {**OPS, "head_norm": 9, "router_linear": 10, "grouped_topk": 11,
         "expert_expand": 12, "expert_contract": 13, "weighted_sum": 14}


@dataclass(frozen=True)
class LingModel(Model):
    dense: int = 4
    expert_ffn: int = 2048
    experts: int = 256
    top_k: int = 8
    shared: int = 1
    groups: int = 8
    selected_groups: int = 4
    rotary_dim: int = 64
    eps: float = 1e-6
    scale: float = 2.5


LING = LingModel(80, 8192, 18432, 64, 8, 157184, 600000, 8192)
MODELS = {"ling-1t": LING}


class LingCompiler(ShapeCompiler):
    primitives = set(CODES) - {"matmul", "add", "mul"}

    @staticmethod
    def check_weight_shape(shape):
        if len(shape) == 3:
            # One independent matrix per routed expert. No numerical weights.
            require(shape[0] == 256, "wrong expert count")
            return (shape[0], *ShapeCompiler.check_weight_shape(shape[1:]))
        return ShapeCompiler.check_weight_shape(shape)

    def infer_op(self, op, args, attrs):
        m = self.config
        t, d, k, f, e = (m[x] for x in ("tokens", "hidden", "top_k", "expert_ffn", "experts"))
        if op in ("head_norm", "rms_norm"):
            require(attrs == {"eps": m["eps"]}, "wrong normalization epsilon")
            if op == "head_norm":
                require(len(args) == 2 and args[0][0] in ((t, d), (t, m["kv_width"]))
                        and args[0][1] == "float32" and args[1] == ((128,), "float32"), "wrong Q/K norm")
                return args[0]
            return infer(op, args, attrs)
        if op == "rope":
            require(attrs == {"theta": m["theta"], "rotary_dim": m["rotary_dim"]}, "wrong RoPE")
            return super().infer_op(op, args, {"theta": m["theta"]})
        # The frontend's abstract floating type maps to BF16, except router
        # logits. Each route entry contains one u32 ID and one f32 coefficient.
        x = ((t, d), "float32")
        route = ((t, k), "route")
        logits = ((t, e), "router_f32")
        expanded = ((t*k, f), "float32")
        contracted = ((t*k, d), "float32")
        signatures = {
            "router_linear": ([x, ((d, e), "float32")], logits),
            "grouped_topk": ([logits, ((e,), "float32")], route),
            "expert_expand": ([x, route, ((e, d, f), "float32")], expanded),
            "expert_contract": ([expanded, route, ((e, f, d), "float32")], contracted),
            "weighted_sum": ([contracted, route], x),
        }
        if op in signatures:
            operands, result = signatures[op]
            expected = dict(k=k, groups=m["groups"], selected_groups=m["selected_groups"],
                            scale=m["scale"]) if op == "grouped_topk" else {}
            require(args == operands and attrs == expected, f"invalid {op} signature")
            return result
        return super().infer_op(op, args, attrs)


def compile_program(m, tokens, salt, source=SOURCE):
    require(m == LING and type(tokens) is int and 0 < tokens <= m.max_tokens
            and len(salt) == 32, "invalid Ling-1T configuration, length or salt")
    d, f, v, e, h = m.hidden, m.ffn, m.vocab, m.experts, m.expert_ffn
    k = d // m.heads * m.kv_heads
    common = dict(attn_norm=[d], q=[d,d], k=[d,k], v=[d,k], q_norm=[128], k_norm=[128],
                  o=[d,d], mlp_norm=[d])
    dense = dict(**common, gate=[d,f], up=[d,f], down=[f,d])
    sparse = dict(**common, router=[d,e], bias=[e], expert_gate=[e,d,h], expert_up=[e,d,h],
                  expert_down=[e,h,d], gate=[d,h], up=[d,h], down=[h,d])
    blocks = [dense]*m.dense + [sparse]*(m.layers-m.dense)
    weights = dict(embedding=[v,d], layers=blocks, final_norm=[d], lm_head=[d,v])
    config = dict(**vars(m), tokens=tokens, num_heads=m.heads, num_kv_heads=m.kv_heads,
                  num_layers=m.layers, kv_width=k)
    compiler = LingCompiler(source, dict(input_length=tokens, config=config, weights=weights))
    nodes = compiler.compile()
    # Routing semantics (sigmoid, bias for selection only, normalized scores,
    # no dropped assignments) are fixed by the opcode and checker identity.
    raw = bytearray(salt + struct.pack("<16I2f", m.layers, d, f, m.heads, m.kv_heads, v, m.theta,
                        m.max_tokens, m.dense, h, e, m.top_k, m.shared, m.groups, m.selected_groups,
                        m.rotary_dim, m.eps, m.scale))
    params = {w["path"]: w for w in compiler.metadata}
    first = 0
    boundaries = set()

    def lower(count, paths):
        nonlocal first
        slots = {"tokens": 255} if not first else {f"t{first-1}": 0}
        for i, path in enumerate(paths):
            w = params[path]
            slots[w["id"]] = 128 + i
            shape = w["shape"]
            # Rank-3 banks have an explicit leading cardinality, then rows and columns.
            raw.extend(struct.pack("<" + "I"*max(2, len(shape)), *(shape if len(shape)>1 else shape+[0])))
        for j, node in enumerate(nodes[first:first+count], 1):
            require(all(arg in slots for arg in node["args"]), "nonlocal layer reference")
            args = [slots[arg] for arg in node["args"]]
            raw.extend(bytes([CODES[node["op"]], *args] + [0]*(3-len(args))))
            slots[node["id"]] = j
        first += count

    lower(1, ["/embedding"])
    boundaries.add(0)
    for i, block in enumerate(blocks):
        lower(18 if i < m.dense else 27, [f"/layers/{i}/{key}" for key in block])
        boundaries.add(first-1)
    lower(2, ["/final_norm", "/lm_head"])
    require(first == len(nodes), "wrong Ling instruction count")
    return bytes(raw), oracle(nodes, compiler.metadata, tokens, d, boundaries)


def oracle(nodes, weights, tokens, hidden, boundaries):
    """Scan all graph edges and all live intervals independently of Rust."""
    shapes = {w["id"]: w["shape"] for w in weights}
    last = {arg: i for i, node in enumerate(nodes) for arg in node["args"]}
    require(shapes.keys() <= last.keys(), "unused weight")
    bias = sum(math.prod(w["shape"]) for w in weights if w["path"].endswith("/bias"))
    params = sum(map(math.prod, shapes.values())) - bias
    mm = attention = kv = peak = arena = 0
    active = {}
    base = 2*tokens*hidden
    for i, node in enumerate(nodes):
        op, args = node["op"], node["args"]
        shape = shapes[node["id"]] = node["shape"]
        if op in ("matmul", "router_linear"):
            mm += math.prod(shapes[args[0]])*shape[1]
        elif op in ("expert_expand", "expert_contract"):
            mm += math.prod(shapes[args[1]]) * math.prod(shapes[args[2]][1:])
        elif op == "causal_attention":
            attention += 2*math.prod(shapes[args[0]])*shapes[args[1]][0]
            kv += 2*sum(math.prod(shapes[a]) for a in args[1:])
        active = {key: pair for key, pair in active.items() if last[key] >= i}
        size = math.prod(shape)*{"route":8, "router_f32":4, "float32":2}[node["dtype"]]
        require(size % 64 == 0, "unaligned Ling slot")
        offset = 0 if i in boundaries else base
        for pos, length in sorted(active.values()):
            if offset+size <= pos:
                break
            offset = max(offset, pos+length)
        require(i not in boundaries or offset == 0, "residual collision")
        active[node["id"]] = (offset, size)
        arena = max(arena, offset+size)
        peak = max(peak, sum(n for _, n in active.values()) + (tokens*8 if i == 0 else 0))
    return dict(logical_macs=mm+attention, matmul_macs=mm, dense_attention_macs=attention,
                parameters=params, referenced_weight_bytes=2*params + 4*bias, kv_payload_bytes=kv,
                peak_live_tensor_bytes=peak, tensor_arena_bytes=arena)


def commitment(program):
    return hashlib.sha256(DOMAIN + program).hexdigest()
