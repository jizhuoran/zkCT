"""The MoE relation checks a static program, not a particular numerical route."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess

import pytest

from benchmarks.llama import ling
from benchmarks.llama.ling_source import audit, index_names
from benchmarks.llama.run import BIN, fixtures, run_host
from zktee.common import read_json, ValidationError
from zktee.zkproof import _environment

M = ling.LING


def test_ling_weight_index_and_expanded_arithmetic():
    names = set(index_names(M))
    assert len(names) == 3 + M.dense*9 + (M.layers-M.dense)*(11+3*M.experts)
    roots = set()
    for t in (1, 128, 512, 2048, 8192):
        raw, cost = ling.compile_program(M, t, bytes(32))
        roots.add(ling.commitment(raw))
        assert cost["parameters"] == 999_705_309_184
        assert cost["referenced_weight_bytes"] == 2*cost["parameters"] + 4*76*256
        # The same nine FFNs are charged however the eight routed IDs vary.
        projections = 80 * (2*8192**2 + 2*8192*1024)
        dense = 4*3*8192*18432
        experts = 76*9*3*8192*2048
        router = 76*8192*256
        expected = t*(projections+dense+experts+router+8192*157184)
        assert cost["matmul_macs"] == expected == 49_765_416_960*t
        assert cost["logical_macs"] == expected + 160*t*t*8192
        assert cost["kv_payload_bytes"] == 80*4*t*1024
        assert cost["peak_live_tensor_bytes"] == 2*t*(8192+157184)
        assert cost["tensor_arena_bytes"] == 2*t*(2*8192+157184)
    assert len(roots) == 1
    assert ling.commitment(raw) != ling.commitment(ling.compile_program(M, 1, b"x"*32)[0])


@pytest.mark.skipif(not os.environ.get("ZKTEE_LING_SOURCE"), reason="requires pinned upstream metadata")
def test_upstream_metadata():
    record = audit(Path(os.environ["ZKTEE_LING_SOURCE"]))
    assert record["revision"] == ling.REVISION
    assert record["checked_tensor_names"] == len(set(index_names(M)))
    assert record["fp32_bias_elements"] == (M.layers-M.dense)*M.experts


@pytest.mark.parametrize("old,new", [
    ("k=config.top_k", "k=7"), ("scale=config.scale", "scale=1.0"),
    ("rotary_dim=config.rotary_dim", "rotary_dim=128"), ("eps=config.eps", "eps=1e-5"),
    ('layer["expert_up"]', 'layer["up"]'), ("+ mlp(x, layer)", ""),
])
def test_bad_ling_frontend(old, new):
    with pytest.raises(ValidationError):
        ling.compile_program(M, 128, bytes(32), ling.SOURCE.replace(old,new))


def test_reject_unsupported_shape_and_suite():
    with pytest.raises(ValidationError):
        ling.compile_program(replace(M, shared=0), 128, bytes(32))
    with pytest.raises(ValidationError):
        fixtures(ling=True, published_large=True)


@pytest.mark.skipif(not BIN.is_file(), reason="build the Llama verifier")
def test_bad_ling_ir_and_bounds(tmp_path):
    env = _environment()
    path = tmp_path / "model.bin"
    raw, cost = ling.compile_program(M, 8192, bytes(32))
    path.write_bytes(raw)
    mac, arena = cost["logical_macs"], cost["tensor_arena_bytes"]
    def execute(t=8192, threshold=mac, capacity=arena):
        return run_host(env, "execute", path, t, threshold, capacity, "-", ling=True)
    assert execute()["journal"]["commitment"] == ling.commitment(raw)
    for args in [(8192, mac+1, arena), (8192, mac, arena-1), (8193,0,2**64-1), (0,0,2**64-1)]:
        with pytest.raises(subprocess.CalledProcessError):
            execute(*args)
    # 32-byte salt and 18 header words, 12-byte embedding, four dense blocks.
    moe = 104 + 12 + 4*160
    for offset, value in [
        (32+11*4,7), (32+12*4,0), (32+14*4,3), (32+15*4,32),  # fanout, shared, groups, RoPE
        (116+4*8,64), (116+3*160+88+4*4,2),                   # Q norm, last dense layer
        (moe+80,1), (moe+248*36+92,1),                        # expert counts in bank descriptors
        (moe+140+18*4+2,13), (moe+248*75+140+25*4+2,20),      # wrong route, unused shared output
        (len(raw)-1,1),
    ]:
        changed = bytearray(raw)
        assert changed[offset] != value
        changed[offset] = value
        path.write_bytes(changed)
        with pytest.raises(subprocess.CalledProcessError):
            execute(8192, 0, 2**64-1)
    for bad in (raw[:-4], raw+b"\0"*4):
        path.write_bytes(bad)
        with pytest.raises(subprocess.CalledProcessError):
            execute(8192, 0, 2**64-1)


@pytest.mark.skipif(not os.environ.get("ZKTEE_LING_RUN"), reason="requires a completed Ling run")
def test_real_ling_receipt_binds_guest_policy_and_root():
    folder = Path(os.environ["ZKTEE_LING_RUN"])
    case = read_json(folder/"cases.json")[0]
    root = case["expected"]["commitment"]
    t, mac, arena = case["limits"]
    receipt = folder/f"ling-1t-t{t}"/"r1/receipt.bin"
    env = _environment()
    def verify(checker=True, tokens=t, pin=root):
        return run_host(env, "verify", receipt, tokens, mac, arena, pin, ling=checker)
    assert verify()["journal"] == case["expected"]
    for kw in (dict(checker=False), dict(tokens=t+1), dict(pin="00"*32)):
        with pytest.raises(subprocess.CalledProcessError):
            verify(**kw)
