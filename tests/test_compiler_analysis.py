import copy

import pytest

from zktee.analysis import analyze, check_policy, decoder_structure, kv_payload_bytes
from zktee.common import ValidationError, canonical
from zktee.compiler import compile_source
from zktee.ir import validate


def test_exact_decoder_cost_and_topology(source, spec, policy):
    ir = compile_source(source, spec)
    r = check_policy(ir, policy)
    # Independent formula: two blocks (Q/K/V/O + SwiGLU + dense attention) and readout.
    t, d, h, kv, vocab = 8, 16, 32, 8, 64
    per_layer = t * (2*d*d + 2*d*kv + 3*d*h) + 2*t*t*d
    assert r["logical_macs"] == 2 * per_layer + t*d*vocab == 49152
    assert r["referenced_weight_bytes"] == (2*vocab*d + d + 2*(2*d + 2*d*d + 2*d*kv + 3*d*h)) * 4 == 26944
    assert r["structure"]["layers"] == 2
    assert r["structure"]["blocks"][0] == {"heads": 4, "kv_heads": 2, "hidden_width": 16, "mlp_width": 32}


def test_canonical_output_ignores_whitespace_and_config_key_order(source, spec):
    modified = copy.deepcopy(spec)
    modified["config"] = dict(reversed(list(spec["config"].items())))
    assert canonical(compile_source(source, spec)) == canonical(compile_source("\n" + source + "\n", modified))


@pytest.mark.parametrize("body", [
    "import os\ndef forward(tokens):\n    return tokens",
    "@evil\ndef forward(tokens):\n    return tokens",
    "def forward(tokens):\n    return __import__('os')",
    "def forward(tokens):\n    return eval('1')",
    "def forward(tokens):\n    return tokens.__class__",
    "def forward(tokens):\n    while True:\n        tokens = tokens\n    return tokens",
    "def forward(tokens):\n    if tokens:\n        return tokens\n    return tokens",
    "def forward(tokens):\n    return [x for x in tokens]",
    "def forward(tokens):\n    return forward(tokens)",
    "def forward(tokens):\n    tokens[0] = 4\n    return tokens",
    "def forward(tokens):\n    return embedding(tokens, weights['embedding'], **config)",
    "def forward(tokens):\n    for i in range(100000):\n        tokens = tokens\n    return tokens",
    "def forward(tokens):\n    config = 7\n    return tokens",
])
def test_reject_unsupported_or_unbounded_python(body, spec):
    with pytest.raises(ValidationError):
        compile_source(body, spec)


def test_dead_matmul_does_not_inflate_macs(source, spec, policy):
    original = compile_source(source, spec)
    padded = source.replace('    for i in range(config.num_layers):',
                            '    junk = x @ weights["layers"][0]["q"]\n    for i in range(config.num_layers):')
    ir = compile_source(padded, spec)
    assert analyze(ir)["logical_macs"] == analyze(original)["logical_macs"]
    assert analyze(ir)["dead_instructions"] == 1
    with pytest.raises(ValidationError, match="dead instructions"):
        check_policy(ir, policy)


def test_shared_weights_count_once_but_macs_per_call(source, spec):
    ir = compile_source(source, spec)
    shared = compile_source(source.replace('weights["layers"][i]', 'weights["layers"][0]'), spec)
    assert analyze(shared)["logical_macs"] == analyze(ir)["logical_macs"]
    assert analyze(shared)["referenced_weight_bytes"] < analyze(ir)["referenced_weight_bytes"]
    assert decoder_structure(shared)["layers"] == 2


def test_config_does_not_prove_layer_count(source, spec, policy):
    truncated = source.replace("range(config.num_layers)", "range(1)")
    ir = compile_source(truncated, spec)
    assert decoder_structure(ir)["layers"] == 1
    with pytest.raises(ValidationError, match="min_decoder_layers"):
        check_policy(ir, policy)


def test_unconnected_declared_architecture_is_rejected(spec, policy):
    source = 'def forward(tokens):\n    x = embedding(tokens, weights["embedding"])\n    return x @ weights["lm_head"]\n'
    with pytest.raises(ValidationError):
        check_policy(compile_source(source, spec), policy)


def test_shape_and_gqa_checks(source, spec):
    broken = copy.deepcopy(spec)
    broken["weights"]["layers"][0]["q"] = [15, 16]
    with pytest.raises(ValidationError, match="matmul shape"):
        compile_source(source, broken)
    broken = copy.deepcopy(spec)
    broken["config"]["num_kv_heads"] = 3
    with pytest.raises(ValidationError, match="GQA"):
        compile_source(source, broken)


def test_forged_ir_shape_cannot_bypass_loader_validation(source, spec):
    ir = compile_source(source, spec)
    ir["instructions"][0]["shape"][1] += 1
    with pytest.raises(ValidationError, match="shape/dtype"):
        validate(ir)


@pytest.mark.parametrize("key,value", [("min_logical_macs", 10**12), ("max_tensor_arena_bytes", 1),
                                       ("input_tokens", 512), ("unknown_threshold", 1),
                                       ("min_decoder_layers", True), ("max_logical_macs", 49151),
                                       ("min_logical_macs", 2**64)])
def test_policy_is_enforced(source, spec, policy, key, value):
    policy[key] = value
    with pytest.raises(ValidationError):
        check_policy(compile_source(source, spec), policy)


def test_kv_payload_and_reserved_pool_counterexample():
    assert kv_payload_bytes(32, 8, 128, 1024) == 128 * 1024**2
    assert kv_payload_bytes(32, 8, 128, 512) == 64 * 1024**2
    threshold = 96 * 1024**2
    assert kv_payload_bytes(32, 8, 128, 1024) > threshold
    assert not kv_payload_bytes(32, 8, 128, 512) > threshold
