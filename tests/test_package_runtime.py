import copy

import numpy as np
import pytest

from zktee.analysis import analyze
from zktee.common import ValidationError, write_json
from zktee.package import build_package, commitment, load_package, save_package
from zktee.runtime import execute


def reference_decoder(spec, weights, ir, tokens):
    """Independent, allocating reference; does not execute source or interpret IR."""
    by_path = {w["path"]: weights[w["id"]] for w in ir["weights"]}
    def norm(x, scale):
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)) * scale
    x = by_path["/embedding"][tokens]
    t = len(tokens)
    for i in range(spec["config"]["num_layers"]):
        w = {key: by_path[f"/layers/{i}/{key}"] for key in spec["weights"]["layers"][i]}
        n = norm(x, w["attn_norm"])
        q, k, v = n @ w["q"], n @ w["k"], n @ w["v"]
        heads, kv_heads = spec["config"]["num_heads"], spec["config"]["num_kv_heads"]
        dim = q.shape[-1] // heads
        q = q.reshape(t, heads, dim)
        k = k.reshape(t, kv_heads, dim)
        v = v.reshape(t, kv_heads, dim)
        a = np.empty_like(q)
        # A token-wise causal reference, unlike the executor's dense head-wise implementation.
        for token in range(t):
            for h in range(heads):
                kh = h // (heads // kv_heads)
                score = k[:token+1, kh] @ q[token, h] / np.sqrt(dim)
                p = np.exp(score - score.max())
                p = p / p.sum()
                a[token, h] = p @ v[:token+1, kh]
        x = x + a.reshape(t, -1) @ w["o"]
        n = norm(x, w["mlp_norm"])
        gate = n @ w["gate"]
        gate = gate / (1 + np.exp(-gate))
        x = x + (gate * (n @ w["up"])) @ w["down"]
    return norm(x, by_path["/final_norm"]) @ by_path["/lm_head"]


def test_execution_matches_independent_causal_reference(bundle, source, spec):
    path, meta = bundle
    loaded, arrays = load_package(path, meta["commitment"])
    tokens = np.arange(8, dtype=np.int64)
    output, stats = execute(loaded["manifest"], arrays, tokens)
    expected = reference_decoder(spec, arrays, loaded["manifest"]["ir"], tokens)
    np.testing.assert_allclose(output, expected, rtol=3e-5, atol=3e-6)
    plan = loaded["manifest"]["plan"]
    assert stats["tensor_arena_bytes"] == plan["arena_bytes"]
    assert stats["observed_live_tensor_bytes"] == plan["peak_live_tensor_bytes"]


@pytest.mark.parametrize("layers,t,d,h,heads,kv_heads", [(1, 1, 6, 9, 3, 1), (3, 5, 12, 17, 3, 3), (2, 7, 8, 11, 4, 2)])
def test_arena_reuse_and_gqa_for_varied_shapes(tmp_path, source, spec, layers, t, d, h, heads, kv_heads):
    # Odd sizes exercise alignment, interval reuse and group mapping beyond the example's powers of two.
    kv_width = d // heads * kv_heads
    spec["config"] = {"num_layers": layers, "num_heads": heads, "num_kv_heads": kv_heads}
    spec["input_length"] = t
    layer = {"attn_norm": [d], "q": [d, d], "k": [d, kv_width], "v": [d, kv_width], "o": [d, d],
             "mlp_norm": [d], "gate": [d, h], "up": [d, h], "down": [h, d]}
    spec["weights"] = {"embedding": [64, d], "final_norm": [d], "lm_head": [d, 64],
                       "layers": [copy.deepcopy(layer) for _ in range(layers)]}
    build_package(source, spec, tmp_path / "varied")
    loaded, arrays = load_package(tmp_path / "varied")
    tokens = np.arange(t, dtype=np.int64)
    output, stats = execute(loaded["manifest"], arrays, tokens)
    expected = reference_decoder(spec, arrays, loaded["manifest"]["ir"], tokens)
    np.testing.assert_allclose(output, expected, rtol=3e-5, atol=3e-6)
    assert stats["observed_live_tensor_bytes"] == loaded["manifest"]["plan"]["peak_live_tensor_bytes"]


def test_attention_is_causal(bundle):
    path, _ = bundle
    meta, arrays = load_package(path)
    first = np.arange(8, dtype=np.int64)
    changed = first.copy()
    changed[5:] += 10
    a, _ = execute(meta["manifest"], arrays, first)
    b, _ = execute(meta["manifest"], arrays, changed)
    np.testing.assert_array_equal(a[:5], b[:5])
    assert not np.array_equal(a[5:], b[5:])


def test_commitment_is_randomized(tmp_path, source, spec):
    a = build_package(source, spec, tmp_path / "a")
    b = build_package(source, spec, tmp_path / "b")
    assert a["manifest"] == b["manifest"]
    assert a["commitment"] != b["commitment"]


def test_reject_weight_substitution(bundle):
    path, meta = bundle
    _, arrays = load_package(path)
    arrays = {k: v.copy() for k, v in arrays.items()}
    arrays["w0"].flat[0] += 1
    np.savez(path / "weights.npz", **arrays)
    with pytest.raises(ValidationError, match="weight content hash"):
        load_package(path, meta["commitment"])


def test_reject_ir_substitution(bundle):
    path, meta = bundle
    forged = copy.deepcopy(meta)
    forged["manifest"]["ir"]["instructions"][1]["attrs"]["eps"] = 0.1
    forged["commitment"] = commitment(forged["salt"], forged["manifest"])
    write_json(path / "package.json", forged)
    with pytest.raises(ValidationError, match="pinned commitment"):
        load_package(path, meta["commitment"])


def test_reject_noncanonical_plan_even_when_commitment_is_recomputed(bundle):
    path, meta = bundle
    forged = copy.deepcopy(meta)
    forged["manifest"]["plan"]["placements"]["t1"]["offset"] = 0
    forged["commitment"] = commitment(forged["salt"], forged["manifest"])
    write_json(path / "package.json", forged)
    with pytest.raises(ValidationError, match="allocation plan"):
        load_package(path, forged["commitment"])


def test_reject_changed_source_bytes(bundle):
    path, _ = bundle
    with (path / "model.py").open("a") as handle:
        handle.write("\n# modified\n")
    with pytest.raises(ValidationError, match="source file hash"):
        load_package(path)


@pytest.mark.parametrize("tokens", [np.zeros(8, dtype=np.float32), np.zeros(7, dtype=np.int64),
                                     np.full(8, -1, dtype=np.int64), np.full(8, 64, dtype=np.int64)])
def test_invalid_requests_fail(bundle, tokens):
    path, _ = bundle
    meta, arrays = load_package(path)
    with pytest.raises(ValidationError):
        execute(meta["manifest"], arrays, tokens)


def test_zero_weights_show_syntactic_cost_is_not_necessary_work(bundle, tmp_path, source):
    path, meta = bundle
    _, arrays = load_package(path)
    zeros = {key: np.zeros_like(value) for key, value in arrays.items()}
    altered = save_package(tmp_path / "zeros", source, meta["manifest"]["ir"], zeros)
    loaded, arrays = load_package(tmp_path / "zeros", altered["commitment"])
    assert analyze(loaded["manifest"]["ir"])["logical_macs"] == 49152
    output, _ = execute(loaded["manifest"], arrays, np.arange(8, dtype=np.int64))
    np.testing.assert_array_equal(output, np.zeros_like(output))
