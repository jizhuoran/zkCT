"""Parity checks plus actual cryptographic verification when a receipt is supplied.

Native relation checks exercise the same Rust function compiled into the guest.
They are deliberately not counted or described as cryptographic proofs.
"""

import copy
import json
import os
from pathlib import Path
import subprocess

import pytest

from zktee.analysis import check_policy
from zktee.common import ValidationError, canonical, digest, read_json, write_json
from zktee.compiler import compile_source
from zktee.ir import make_plan
from zktee.package import commitment, load_package
from zktee.zkproof import DEFAULT_BINARY, _environment, identity, inspect_relation, verify_static

BINARY_AVAILABLE = DEFAULT_BINARY.is_file()
requires_binary = pytest.mark.skipif(not BINARY_AVAILABLE, reason="build the real Rust ZK backend first")


def native_call(tmp_path, meta, policy, *, preimage=None, reveal=False):
    obj = {"salt": meta["salt"], "manifest": meta["manifest"]}
    private = tmp_path / "witness.json"
    private.write_bytes(canonical({"preimage": preimage or canonical(obj).decode(),
                                  "policy_json": canonical(policy).decode(), "reveal_cost": reveal}))
    result = subprocess.run([str(DEFAULT_BINARY), "check", "--input", str(private)],
                            capture_output=True, text=True, env=_environment())
    return result


@requires_binary
def test_native_commitment_cost_and_plan_parity(bundle, policy):
    path, meta = bundle
    report = check_policy(meta["manifest"]["ir"], policy)
    out = inspect_relation(path, policy)
    assert out["mode"] == "native-check-not-a-proof"
    assert out["journal"]["commitment"] == meta["commitment"]
    assert out["journal"]["policy_digest"] == digest("zktee/policy/v1", policy)
    assert out["journal"]["costs"] is None
    assert out["private_report"]["plan"] == report["tensor_plan"]
    assert out["private_report"]["costs"]["logical_macs"] == report["logical_macs"]
    exact = inspect_relation(path, policy, reveal_cost=True)
    assert exact["journal"]["costs"] == exact["private_report"]["costs"]


@requires_binary
def test_nondefault_json_spelling_is_bound_identically_by_guest_and_loader(bundle, policy):
    path, meta = bundle
    original = meta["commitment"]
    preimage = json.dumps({"salt": meta["salt"], "manifest": meta["manifest"]}, indent=2).encode()
    (path / "commitment_preimage.json").write_bytes(preimage)
    meta["commitment"] = commitment(meta["salt"], meta["manifest"], encoded_preimage=preimage)
    write_json(path / "package.json", meta)
    assert meta["commitment"] != original
    load_package(path, meta["commitment"])
    result = inspect_relation(path, policy, guest=True)
    assert result["journal"]["commitment"] == meta["commitment"]
    # A preserved byte blob cannot silently describe different semantic metadata.
    (path / "commitment_preimage.json").write_bytes(preimage.replace(b'"eps": 1e-05', b'"eps": 0.1'))
    with pytest.raises(ValidationError, match="preimage/manifest mismatch"):
        load_package(path, meta["commitment"])


@requires_binary
@pytest.mark.parametrize("layers", [1, 2, 4, 8])
def test_varied_layer_cost_and_plan_parity(tmp_path, bundle, source, spec, policy, layers):
    _, meta = bundle
    spec["config"]["num_layers"] = layers
    spec["weights"]["layers"] = [copy.deepcopy(spec["weights"]["layers"][0]) for _ in range(layers)]
    ir = compile_source(source, spec)
    meta = copy.deepcopy(meta)
    meta["manifest"]["ir"] = ir
    meta["manifest"]["plan"] = make_plan(ir)
    meta["manifest"]["weight_digests"] = {w["id"]: "a"*64 for w in ir["weights"]}
    policy.update(min_decoder_layers=0, min_referenced_weight_bytes=0, min_logical_macs=0)
    expected = check_policy(ir, policy)
    r = native_call(tmp_path, meta, policy, reveal=True)
    assert r.returncode == 0, r.stderr
    actual = json.loads(r.stdout)
    assert actual["private_report"]["plan"] == expected["tensor_plan"]
    assert actual["journal"]["costs"]["logical_macs"] == expected["logical_macs"]
    assert actual["journal"]["commitment"] == commitment(meta["salt"], meta["manifest"])


@requires_binary
@pytest.mark.parametrize("attack", ["op", "shape", "dtype", "forward-ref", "dead-code", "plan-alias",
                                     "cost-too-high", "cost-too-low", "layers", "policy-unknown",
                                     "policy-null", "digest", "duplicate-json", "duplicate-attrs"])
def test_native_guest_relation_rejects_malicious_witness(tmp_path, bundle, policy, attack):
    _, meta = bundle
    meta = copy.deepcopy(meta)
    ir = meta["manifest"]["ir"]
    if attack == "op":
        ir["instructions"][0]["op"] = "custom_cuda"
    elif attack == "shape":
        ir["instructions"][0]["shape"][1] += 1
    elif attack == "dtype":
        ir["instructions"][0]["dtype"] = "float16"
    elif attack == "forward-ref":
        ir["instructions"][0]["args"][0] = "t30"
    elif attack == "dead-code":
        node = copy.deepcopy(ir["instructions"][0])
        node["id"] = f't{len(ir["instructions"])}'
        ir["instructions"].append(node)
        meta["manifest"]["plan"] = make_plan(ir)
    elif attack == "plan-alias":
        meta["manifest"]["plan"]["placements"]["t1"]["offset"] = 0
    elif attack == "cost-too-high":
        policy["min_logical_macs"] = 49153
    elif attack == "cost-too-low":
        policy["max_logical_macs"] = 49151
    elif attack == "layers":
        policy["min_decoder_layers"] = 3
    elif attack == "policy-unknown":
        policy["pretend_approved"] = True
    elif attack == "policy-null":
        policy["min_logical_macs"] = None
    elif attack == "digest":
        meta["manifest"]["weight_digests"]["w0"] = "x"*64
    text = canonical({"salt": meta["salt"], "manifest": meta["manifest"]}).decode()
    if attack == "duplicate-json":
        text = text.replace('"salt":', '"salt":"' + 'a'*64 + '","salt":', 1)
    elif attack == "duplicate-attrs":
        text = text.replace('"eps":', '"eps":0.01,"eps":', 1)
    r = native_call(tmp_path, meta, policy, preimage=text)
    assert r.returncode != 0, r.stdout


def test_no_fake_proofs_allowed(monkeypatch):
    monkeypatch.setenv("RISC0_DEV_MODE", "1")
    with pytest.raises(ValidationError, match="forbidden"):
        _environment()


@requires_binary
def test_host_also_refuses_dev_mode():
    env = _environment()
    env["RISC0_DEV_MODE"] = "1"
    r = subprocess.run([str(DEFAULT_BINARY), "identity"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "forbidden" in r.stderr


@requires_binary
def test_actual_guest_uses_same_commitment_and_rejects_bad_cost(tmp_path, bundle, policy):
    path, meta = bundle
    result = inspect_relation(path, policy, guest=True)
    assert result["mode"] == "guest-execution-not-a-proof"
    assert result["journal"]["commitment"] == meta["commitment"]
    assert result["journal"]["policy_digest"] == digest("zktee/policy/v1", policy)
    assert result["journal"]["costs"] is None
    bad = dict(policy, min_logical_macs=49153)
    private = tmp_path / "witness.json"
    private.write_bytes(canonical({"preimage": canonical({"salt": meta["salt"], "manifest": meta["manifest"]}).decode(),
                                  "policy_json": canonical(bad).decode(), "reveal_cost": False}))
    r = subprocess.run([str(DEFAULT_BINARY), "execute", "--input", str(private)],
                       capture_output=True, text=True, env=_environment())
    assert r.returncode != 0 and "min_logical_macs" in r.stderr


PROOF_RUN = os.environ.get("ZKTEE_TEST_PROOF")


@pytest.mark.skipif(not (BINARY_AVAILABLE and PROOF_RUN), reason="set ZKTEE_TEST_PROOF to a real proof directory")
def test_real_public_verification_without_private_package(tmp_path, policy):
    import shutil
    public = tmp_path / "public-only"
    shutil.copytree(PROOF_RUN, public)
    doc = read_json(public / "proof.json")
    c = doc["journal"]["commitment"]
    exact = doc["journal"]["disclosure"] == "exact"
    (public / "model.hash").write_text(c + "\n")
    result = verify_static(public, c, policy, reveal_cost=exact)
    assert result["status"] == "static-zk-verified" and result["zero_knowledge"]
    assert not result["inference_proven"] and not result["hardware_attested"]
    assert result["image_id"] == identity()["image_id"]
    (public / "model.hash").write_text("0" * 64 + "\n")
    with pytest.raises(ValidationError, match="model.hash"):
        verify_static(public, c, policy, reveal_cost=exact)
    (public / "model.hash").write_text(c + "\n")
    with pytest.raises(ValidationError):
        verify_static(public, "0" * 64, policy, reveal_cost=exact)
    weaker = dict(policy, min_logical_macs=0)
    with pytest.raises(ValidationError):
        verify_static(public, c, weaker, reveal_cost=exact)
    with pytest.raises(ValidationError):
        verify_static(public, c, policy, reveal_cost=not exact)
    changed = copy.deepcopy(doc)
    changed["image_id"] = "0" * 64
    (public / "proof.json").write_text(json.dumps(changed))
    with pytest.raises(ValidationError):
        verify_static(public, c, policy, reveal_cost=exact)
    # Metadata cannot be used to replace the journal that is actually proven.
    changed = copy.deepcopy(doc)
    changed["journal"]["commitment"] = "0" * 64
    (public / "proof.json").write_text(json.dumps(changed))
    with pytest.raises(ValidationError):
        verify_static(public, "0" * 64, policy, reveal_cost=exact)
    (public / "proof.json").write_text(json.dumps(doc))
    # Mutating a seal while preserving its length must fail cryptographic verification.
    blob = bytearray((public / "receipt.bin").read_bytes())
    blob[len(blob)//2] ^= 1
    (public / "receipt.bin").write_bytes(blob)
    with pytest.raises(ValidationError):
        verify_static(public, c, policy, reveal_cost=exact)
