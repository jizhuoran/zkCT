"""Compile a restricted Python forward to a shape-only, static BF16 Llama IR."""

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from zktee.compiler import Compiler, Ref
from zktee.ir import infer, require

DOMAIN = b"zktee/llama-bf16-ir/v1\0"
SOURCE = Path(__file__).with_name("decoder.py").read_text()


@dataclass(frozen=True)
class Model:
    layers: int
    hidden: int
    ffn: int
    heads: int
    kv_heads: int
    vocab: int
    theta: int
    max_tokens: int

    @property
    def lengths(self):
        return (128, 512, 2048, self.max_tokens)


MODELS = {
    "llama-2-7b": Model(32, 4096, 11008, 32, 32, 32000, 10000, 4096),
    "llama-3-8b": Model(32, 4096, 14336, 32, 8, 128256, 500000, 8192),
    "llama-3-70b": Model(80, 8192, 28672, 64, 8, 128256, 500000, 8192),
}
# Released dense models above 100B. max_tokens is the experiment's cap.
# The resource IR records RoPE base, not the numerical frequency schedule.
PUBLISHED_LARGE = {
    "mistral-large-2407": Model(88, 12288, 28672, 96, 8, 32768, 1000000, 8192),
    "llama-3.1-405b": Model(126, 16384, 53248, 128, 8, 128256, 500000, 8192),
}
OPS = {"embedding": 1, "rms_norm": 2, "matmul": 3, "rope": 4,
       "causal_attention": 5, "add": 6, "silu": 7, "mul": 8}


class ShapeCompiler(Compiler):
    """Reuse the AST interpreter and shape rules without allocating any tensor.

    The frontend uses float32 as the abstract floating type. Lowering maps all
    floating slots to BF16. No v1 runtime bundle is produced or loaded here.
    """
    primitives = Compiler.primitives | {"rope"}

    @staticmethod
    def check_weight_shape(shape):
        require(1 <= len(shape) <= 2 and all(type(x) is int and 0 < x <= 262144 for x in shape),
                "invalid static weight shape")
        return tuple(shape)

    def infer_op(self, op, args, attrs):
        if op == "rope":
            require(len(args) == 1 and len(args[0][0]) == 2 and args[0][1] == "float32"
                    and attrs == {"theta": self.config["theta"]}, "invalid RoPE")
            return args[0]
        if op == "rms_norm":
            require(attrs == {"eps": 1e-5}, "unsupported epsilon")
        if op == "causal_attention":
            require(attrs == {"heads": self.config["num_heads"], "kv_heads": self.config["num_kv_heads"]},
                    "attention settings differ from header")
        return infer(op, args, attrs, max_attention_elements=1 << 44)

    def compile(self):
        output = self.call("forward", [Ref("tokens", self.input_shape, "int64")])
        require(output.id == self.instructions[-1]["id"], "noncanonical readout")
        return self.instructions


def compile_program(model, tokens, salt, source=SOURCE):
    """Return the committed IR bytes (length-parametric) and independent cost oracle."""
    m = model
    require(len(salt) == 32 and type(tokens) is int and 0 < tokens <= m.max_tokens, "bad salt/length")
    require(m.heads > 0 and m.kv_heads > 0 and m.hidden % (2 * m.heads) == 0
            and m.heads % m.kv_heads == 0, "invalid head grouping")
    d, f, v = m.hidden, m.ffn, m.vocab
    k = d // m.heads * m.kv_heads
    block = {"attn_norm": [d], "q": [d, d], "k": [d, k], "v": [d, k], "o": [d, d],
             "mlp_norm": [d], "gate": [d, f], "up": [d, f], "down": [f, d]}
    weights = {"embedding": [v, d], "layers": [block] * m.layers, "final_norm": [d], "lm_head": [d, v]}
    config = {"num_layers": m.layers, "num_heads": m.heads, "num_kv_heads": m.kv_heads, "theta": m.theta}
    compiler = ShapeCompiler(source, {"input_length": tokens, "config": config, "weights": weights})
    nodes = compiler.compile()
    require(len(nodes) == 16 * m.layers + 3, "wrong instruction count")
    params = {w["path"]: w for w in compiler.metadata}
    raw = bytearray(salt + struct.pack("<8I", m.layers, d, f, m.heads, m.kv_heads, v, m.theta, m.max_tokens))

    def lower(first, count, paths):
        slots = {"tokens": 255} if first == 0 else {f"t{first - 1}": 0}
        for i, path in enumerate(paths):
            param = params[path]
            slots[param["id"]] = 128 + i
            dims = param["shape"]
            raw.extend(struct.pack("<II", dims[0], dims[1] if len(dims) == 2 else 0))
        for j, node in enumerate(nodes[first:first + count], 1):
            require(all(arg in slots for arg in node["args"]), "nonlocal layer reference")
            args = [slots[arg] for arg in node["args"]]
            raw.extend(bytes([OPS[node["op"]], *args] + [0] * (3 - len(args))))
            slots[node["id"]] = j

    lower(0, 1, ["/embedding"])
    for i in range(m.layers):
        lower(1 + 16 * i, 16, [f"/layers/{i}/{key}" for key in block])
    lower(1 + 16 * m.layers, 2, ["/final_norm", "/lm_head"])
    return bytes(raw), oracle(nodes, compiler.metadata, tokens, d)


def oracle(nodes, weights, tokens, hidden):
    """Scan all expanded operations, independently of the guest's block summary."""
    shapes = {w["id"]: w["shape"] for w in weights}
    last = {arg: i for i, node in enumerate(nodes) for arg in node["args"]}
    params = sum(math.prod(shape) for key, shape in shapes.items() if key in last)
    mm = attn = kv = peak = arena = 0
    active = {}
    def align(size):
        return (size + 63) // 64 * 64
    base = align(2 * tokens * hidden)
    for i, node in enumerate(nodes):
        op, args = node["op"], node["args"]
        shape = shapes[node["id"]] = node["shape"]
        if op == "matmul":
            mm += math.prod(shapes[args[0]]) * shape[1]
        if op == "causal_attention":
            attn += 2 * math.prod(shapes[args[0]]) * shapes[args[1]][0]
            kv += 2 * (math.prod(shapes[args[1]]) + math.prod(shapes[args[2]]))
        # A disconnected result has no future use. The guest still receives
        # the complete instruction stream and must reject its topology.
        active = {key: pair for key, pair in active.items() if last.get(key, -1) >= i}
        size = 2 * math.prod(shape)
        if i == 0 or (i % 16 == 0 and i < len(nodes) - 2):
            offset = 0
            require(all(pos >= base for pos, _ in active.values()), "residual slot collision")
        else:
            offset = base
            for pos, length in sorted(active.values()):
                if offset + align(size) <= pos:
                    break
                offset = max(offset, pos + align(length))
        active[node["id"]] = (offset, size)
        arena = max(arena, offset + align(size))
        peak = max(peak, sum(n for _, n in active.values()) + (tokens * 8 if i == 0 else 0))
    return dict(logical_macs=mm + attn, matmul_macs=mm, dense_attention_macs=attn,
                parameters=params, referenced_weight_bytes=2 * params, kv_payload_bytes=kv,
                peak_live_tensor_bytes=peak, tensor_arena_bytes=arena)


def commitment(program):
    return hashlib.sha256(DOMAIN + program).hexdigest()
