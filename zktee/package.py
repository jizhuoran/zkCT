"""Salted private model bundles. The public commitment covers executable IR and plan."""

import hashlib
import secrets
from pathlib import Path

import numpy as np

from .common import array_digest, canonical, parse_json, read_json, write_json
from .compiler import compile_source
from .ir import ABI, make_plan, require, validate


def commitment(salt, manifest, *, encoded_preimage=None):
    require(isinstance(salt, str) and len(salt) == 64, "invalid commitment blinding salt")
    try:
        require(len(bytes.fromhex(salt)) == 32, "invalid commitment salt")
    except ValueError as exc:
        from .common import ValidationError
        raise ValidationError("invalid commitment salt") from exc
    expected = canonical({"salt": salt, "manifest": manifest})
    encoded = expected if encoded_preimage is None else encoded_preimage
    require(isinstance(encoded, bytes) and len(encoded) <= 8 * 1024**2, "invalid commitment preimage size")
    # Identity binds serialization bytes. A prover can choose a non-default JSON
    # spelling, but must preserve exactly those bytes for the loader as well.
    require(canonical(parse_json(encoded)) == expected, "commitment preimage/manifest mismatch")
    return hashlib.sha256(b"zktee/model-commitment/v1\x00" + encoded).hexdigest()


def package_preimage(path, meta):
    preserved = Path(path) / "commitment_preimage.json"
    if preserved.exists():
        require(preserved.stat().st_size <= 8 * 1024**2, "commitment preimage too large")
        return preserved.read_bytes()
    return canonical({"salt": meta["salt"], "manifest": meta["manifest"]})


def build_package(source, spec, destination, *, seed=7):
    """Generate synthetic weights for experiments, never trained model weights."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(destination.iterdir()), "package destination must be empty")
    ir = compile_source(source, spec)
    rng = np.random.default_rng(seed)
    arrays = {}
    for weight in ir["weights"]:
        shape = weight["shape"]
        if len(shape) == 1:
            value = np.ones(shape, dtype=np.float32)
        else:
            value = (rng.standard_normal(shape) * 0.1).astype(np.float32)
        arrays[weight["id"]] = value
    return save_package(destination, source, ir, arrays)


def save_package(destination, source, ir, arrays):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    types = validate(ir)
    require(set(arrays) == {w["id"] for w in ir["weights"]}, "weight set mismatch")
    for ident, value in arrays.items():
        require(isinstance(value, np.ndarray) and value.dtype == np.dtype("float32")
                and tuple(value.shape) == types[ident][0] and np.isfinite(value).all(), "invalid weights")
    manifest = {"schema": "zktee/manifest/v1", "abi": ABI, "ir": ir, "plan": make_plan(ir),
                "weight_digests": {key: array_digest(value) for key, value in arrays.items()},
                "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    salt = secrets.token_hex(32)
    meta = {"salt": salt, "manifest": manifest, "commitment": commitment(salt, manifest)}
    np.savez(destination / "weights.npz", **arrays)
    (destination / "model.py").write_text(source)
    write_json(destination / "package.json", meta)
    return meta


def load_package(path, expected_commitment=None):
    """Validate loaded bytes. No architecture/resource thresholds are evaluated here."""
    path = Path(path)
    meta = read_json(path / "package.json")
    require(set(meta) == {"salt", "manifest", "commitment"}, "invalid private package")
    manifest = meta["manifest"]
    require(set(manifest) == {"schema", "abi", "ir", "plan", "weight_digests", "source_sha256"}, "invalid manifest fields")
    require(manifest["schema"] == "zktee/manifest/v1" and manifest["abi"] == ABI, "unsupported package ABI")
    actual = commitment(meta["salt"], manifest, encoded_preimage=package_preimage(path, meta))
    require(actual == meta["commitment"], "package commitment mismatch")
    if expected_commitment is not None:
        require(actual == expected_commitment, "loaded model does not match pinned commitment")
    types = validate(manifest["ir"])
    # This is canonical plan/safety validation; not a resource-threshold checker.
    require(canonical(manifest["plan"]) == canonical(make_plan(manifest["ir"])), "invalid tensor allocation plan")
    require(hashlib.sha256((path / "model.py").read_bytes()).hexdigest() == manifest["source_sha256"], "source file hash mismatch")
    expected = {w["id"] for w in manifest["ir"]["weights"]}
    require(set(manifest["weight_digests"]) == expected, "weight digest set mismatch")
    arrays = {}
    with np.load(path / "weights.npz", allow_pickle=False) as archive:
        require(set(archive.files) == expected and len(archive.files) == len(expected), "weight archive set mismatch")
        for key in expected:
            value = archive[key]
            require(value.dtype == np.dtype("float32") and tuple(value.shape) == types[key][0], "loaded weight type mismatch")
            require(np.isfinite(value).all() and array_digest(value) == manifest["weight_digests"][key], "weight content hash mismatch")
            value.setflags(write=False)
            arrays[key] = value
    return meta, arrays
