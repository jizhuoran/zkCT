"""Check accounting independently and exercise adversarial witnesses in the actual guest."""

import os
from pathlib import Path
import subprocess

import pytest

from benchmarks.llama.program import MODELS, Model, SOURCE, commitment, compile_program
from benchmarks.llama.run import BIN, cpu_env, run_host
from zktee.common import read_json

requires_guest = pytest.mark.skipif(not BIN.is_file(), reason="build the Llama benchmark first")


@pytest.mark.parametrize("name,parameters,kv_per_token", [
    ("llama-2-7b", 6_738_415_616, 524_288),
    ("llama-3-8b", 8_030_261_248, 131_072),
    ("llama-3-70b", 70_553_706_496, 327_680),
])
def test_prefill_contract(name, parameters, kv_per_token):
    m = MODELS[name]
    roots = set()
    for t in m.lengths:
        raw, costs = compile_program(m, t, bytes(32))
        roots.add(commitment(raw))
        # All weights except embedding and norms are projected once per position.
        projected = parameters - m.vocab * m.hidden - (2 * m.layers + 1) * m.hidden
        assert costs["parameters"] == parameters
        assert costs["referenced_weight_bytes"] == 2 * parameters
        assert costs["logical_macs"] == t * projected + 2 * m.layers * t**2 * m.hidden
        assert costs["kv_payload_bytes"] == kv_per_token * t
        assert costs["tensor_arena_bytes"] >= costs["peak_live_tensor_bytes"]
    assert len(roots) == 1


@requires_guest
def test_non_aligned_custom_shapes_and_vocabulary(tmp_path):
    # Not a named preset. Non-aligned sizes exercise padding and FFN-dominated liveness.
    m = Model(3, 24, 97, 6, 2, 31, 10000, 256)
    raw, costs = compile_program(m, 7, bytes(32))
    path = tmp_path / "input"
    path.write_bytes(raw)
    result = run_host(cpu_env(2), "execute", path, 7, 0, 2**64 - 1, "-")
    assert result["journal"]["commitment"] == commitment(raw)
    assert costs.items() <= result["journal"].items()
    assert costs["peak_live_tensor_bytes"] == 2 * 7 * (24 + 3 * 97)


@requires_guest
@pytest.mark.parametrize("model,t", [
    (Model(1, 2, 1, 1, 1, 1, 1, 1), 1),  # no repeated blocks
    (Model(2, 128, 12, 8, 1, 5, 1, 256), 3),  # down projection reaches 4D
    (Model(3, 24, 25, 6, 2, 7, 1, 256), 1),  # wider FFN fits after rounding
    (Model(4, 24, 25, 6, 2, 7, 1, 256), 33),  # same FFN no longer fits
    (Model(5, 128, 128, 8, 8, 17, 1, 256), 3),
    (Model(2, 16384, 65536, 128, 128, 262144, 1, 8192), 8192),
])
def test_optimized_plan_matches_first_fit_and_expanded_graph(tmp_path, model, t):
    raw, costs = compile_program(model, t, bytes(32))
    path = tmp_path / "input"
    path.write_bytes(raw)
    env = cpu_env(2)
    args = ("execute", path, t, costs["logical_macs"], costs["tensor_arena_bytes"], "-")
    original = run_host(env, *args, baseline=True)
    optimized = run_host(env, *args)
    assert original["image_id"] != optimized["image_id"]
    assert original["journal"] == optimized["journal"]
    assert costs.items() <= optimized["journal"].items()
    assert optimized["journal"]["commitment"] == commitment(raw)


@requires_guest
@pytest.mark.parametrize("mutation", [
    "last-layer-shape", "wrong-rope-edge", "wrong-heads", "trailing", "truncated",
    "missing-layer", "wrong-weights", "context", "min-mac", "arena",
    "second-layer-first-byte", "middle-layer-operand", "last-layer-last-byte",
])
def test_guest_refuses_invalid_program_or_policy(tmp_path, mutation):
    m = MODELS["llama-3-70b"]
    t = m.max_tokens
    src = SOURCE.replace("rope(k,", "rope(v,") if mutation == "wrong-rope-edge" else SOURCE
    if mutation == "wrong-weights":
        src = SOURCE.replace('layer["up"]', 'layer["gate"]')
    raw, cost = compile_program(m, t, bytes(32), src)
    raw = bytearray(raw)
    if mutation == "last-layer-shape":
        raw[-24 - 136] ^= 1
    if mutation == "second-layer-first-byte":
        raw[32 + 32 + 12 + 136] ^= 1
    if mutation == "middle-layer-operand":
        raw[32 + 32 + 12 + 40 * 136 + 9 * 8 + 4 * 6 + 2] ^= 1
    if mutation == "last-layer-last-byte":
        raw[-25] ^= 1
    if mutation == "wrong-heads":
        raw[32 + 4 * 4] = 7
    if mutation == "trailing":
        raw.extend(bytes(4))
    if mutation == "truncated":
        raw.pop()
    if mutation == "missing-layer":
        del raw[-24 - 136:-24]
    path = tmp_path / "input"
    path.write_bytes(raw)
    policy = [t + (mutation == "context"), cost["logical_macs"] + (mutation == "min-mac"),
              cost["tensor_arena_bytes"] - (mutation == "arena")]
    result = subprocess.run([BIN, "execute", path, *map(str, policy), "-"], env=cpu_env(2),
                            capture_output=True, text=True)
    assert result.returncode != 0 and not result.stdout
    assert "guest" in result.stderr.lower() or "panicked" in result.stderr.lower(), result.stderr


@pytest.mark.skipif(not os.environ.get("ZKTEE_LLAMA_RUN"), reason="supply a completed real matrix")
def test_real_receipt_binds_length_limits_root_and_seal(tmp_path):
    out = Path(os.environ["ZKTEE_LLAMA_RUN"])
    case = read_json(out / "cases.json")[0]
    t, mac, arena = case["limits"]
    path = out / f"{case['model']}-t{t}" / "r1" / "receipt.bin"
    root = case["expected"]["commitment"]
    env = cpu_env(2)
    baseline = read_json(out / "environment.json").get("checker", "baseline") == "baseline"
    assert run_host(env, "verify", path, t, mac, arena, root, baseline=baseline)["journal"] == case["expected"]
    with pytest.raises(subprocess.CalledProcessError):
        run_host(env, "verify", path, t, mac, arena, root, baseline=not baseline)
    for args in [(t + 1, mac, arena, root), (t, mac - 1, arena, root),
                 (t, mac, arena + 1, root), (t, mac, arena, "00" * 32)]:
        with pytest.raises(subprocess.CalledProcessError):
            run_host(env, "verify", path, *args, baseline=baseline)
    corrupted = bytearray(path.read_bytes())
    corrupted[len(corrupted) // 2] ^= 1
    bad = tmp_path / "bad.bin"
    bad.write_bytes(corrupted)
    with pytest.raises(subprocess.CalledProcessError):
        run_host(env, "verify", bad, t, mac, arena, root, baseline=baseline)
