"""Real static ZK proofs. Verification uses only public evidence and client pins.

No TEE or inference claims are made here. Native/guest execution without a seal
is exposed as a diagnostic operation and never accepted by the proof verifier.
"""

import json
import os
from pathlib import Path
import subprocess
import tempfile

from .analysis import check_policy
from .common import ValidationError, canonical, digest
from .ir import require
from .package import load_package, package_preimage

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "zk" / "target" / "release" / "zktee-proof"


def _environment():
    require(os.environ.get("RISC0_DEV_MODE", "").lower() in ("", "0", "false"), "RISC0_DEV_MODE is forbidden for real proofs")
    env = os.environ.copy()
    # Explicitly choose a local process. The host has no cloud prover feature.
    env["RISC0_PROVER"] = "ipc"
    env["RISC0_EXECUTOR"] = "ipc"
    env["PATH"] = str(Path.home() / ".cargo" / "bin") + os.pathsep + env.get("PATH", "")
    return env


def _run(arguments, *, binary=DEFAULT_BINARY):
    binary = Path(binary).resolve()
    require(binary.is_file(), "ZK binary missing. Run bash scripts/build_zk.sh first.")
    completed = subprocess.run([str(binary), *map(str, arguments)], text=True, capture_output=True, env=_environment())
    if completed.returncode:
        # Host errors should carry predicates/verification failures, never the private witness.
        raise ValidationError("ZK backend rejected operation: " + completed.stderr.strip()[-3000:])
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ValidationError("invalid ZK backend response") from exc


def identity(*, binary=DEFAULT_BINARY):
    return _run(["identity"], binary=binary)


def _witness_file(package_path, policy, reveal_cost):
    meta, _ = load_package(package_path)
    # Quick prover-side feedback only. The guest repeats all checks independently.
    check_policy(meta["manifest"]["ir"], policy)
    value = {"preimage": package_preimage(package_path, meta).decode(),
             "policy_json": canonical(policy).decode(), "reveal_cost": reveal_cost}
    return meta, value


def _with_witness(package_path, policy, reveal_cost, operation, *, output=None, binary=DEFAULT_BINARY):
    require(type(reveal_cost) is bool, "reveal_cost must be boolean")
    meta, value = _witness_file(package_path, policy, reveal_cost)
    # NamedTemporaryFile creates mode 0600; witness is never placed in the public proof directory.
    with tempfile.NamedTemporaryFile(mode="wb", prefix="zktee-private-witness-", suffix=".json") as handle:
        handle.write(canonical(value))
        handle.flush()
        arguments = [operation, "--input", handle.name]
        if output is not None:
            arguments += ["--output", str(Path(output).resolve())]
        result = _run(arguments, binary=binary)
    return meta, result


def inspect_relation(package_path, policy, *, reveal_cost=False, guest=False, binary=DEFAULT_BINARY):
    """Diagnostic: no cryptographic proof. Native mode returns a PRIVATE cost report."""
    _, result = _with_witness(package_path, policy, reveal_cost, "execute" if guest else "check", binary=binary)
    return result


def prove_static(package_path, policy, output, *, reveal_cost=False, binary=DEFAULT_BINARY):
    meta, result = _with_witness(package_path, policy, reveal_cost, "prove", output=output, binary=binary)
    # Independently check the emitted evidence against client-side public values.
    verified = verify_static(output, meta["commitment"], policy, reveal_cost=reveal_cost, binary=binary)
    hash_file = Path(output).resolve() / "model.hash"
    hash_file.write_bytes((verified["journal"]["commitment"] + "\n").encode("ascii"))
    return {"model_commitment": meta["commitment"], "model_hash_file": str(hash_file),
            "proof_directory": str(Path(output).resolve()), "verification": verified, "metrics": result["metrics"]}


def verify_static(proof_path, expected_commitment, expected_policy, *, reveal_cost=False, binary=DEFAULT_BINARY):
    """Does not load package.py files, weights, IR, source or commitment salt."""
    require(isinstance(expected_commitment, str) and len(expected_commitment) == 64
            and all(c in "0123456789abcdef" for c in expected_commitment), "invalid expected commitment")
    require(type(reveal_cost) is bool, "reveal_cost must be boolean")
    hash_file = Path(proof_path) / "model.hash"
    if hash_file.exists():
        require(hash_file.stat().st_size == 65
                and hash_file.read_bytes() == (expected_commitment + "\n").encode("ascii"),
                "published model.hash does not match client-pinned commitment")
    # Canonical policy digest is a public pin; prover-supplied policy is not trusted.
    policy_digest = digest("zktee/policy/v1", expected_policy)
    return _run(["verify", "--proof", Path(proof_path).resolve(), "--commitment", expected_commitment,
                 "--policy-digest", policy_digest, "--disclosure", "exact" if reveal_cost else "threshold"], binary=binary)
