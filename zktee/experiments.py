"""Small reproducible experiments with explicit accounting and assurance scopes."""

import copy
import time

import numpy as np

from .analysis import analyze, kv_payload_bytes
from .client import LocalAuditClient, public_statement, verify_production
from .common import ValidationError, write_json
from .compiler import compile_source
from .executor import DevelopmentExecutor
from .package import load_package
from .protocol import executor_digest, nonce


def run_attacks(package_path, policy, key):
    meta, _ = load_package(package_path)
    endpoint = DevelopmentExecutor(package_path, meta["commitment"], key)
    results = []

    def client():
        return LocalAuditClient(package_path, meta["commitment"], policy, endpoint.public_key, executor_digest())

    def rejected(name, action):
        try:
            action()
        except ValidationError as exc:
            results.append({"attack": name, "rejected": True, "reason": str(exc)})
        else:
            results.append({"attack": name, "rejected": False})

    c = client()
    session_challenge = nonce()
    evidence = endpoint.open_session(session_challenge)
    c.accept_session(evidence, session_challenge)
    tokens = np.arange(policy["input_tokens"], dtype=np.int64) % 4
    challenge = nonce()
    output, receipt = endpoint.infer(tokens, challenge)
    changed = output.copy()
    changed.flat[0] += 1
    rejected("modified-output", lambda: c.verify_response(tokens, changed, receipt, challenge))
    changed_input = tokens.copy()
    changed_input[0] += 1
    rejected("substituted-request", lambda: c.verify_response(changed_input, output, receipt, challenge))
    rejected("wrong-challenge", lambda: c.verify_response(tokens, output, receipt, nonce()))
    forged = copy.deepcopy(receipt)
    forged["payload"]["commitment"] = "0" * 64
    rejected("edited-model-identity", lambda: c.verify_response(tokens, output, forged, challenge))
    c.verify_response(tokens, output, receipt, challenge)
    rejected("replayed-response", lambda: c.verify_response(tokens, output, receipt, challenge))
    rejected("replayed-session", lambda: c.accept_session(evidence, session_challenge))
    rejected("different-pinned-model", lambda: load_package(package_path, "0" * 64))
    rejected("production-without-zk-and-tee", lambda: verify_production(public_statement(meta["commitment"], policy), evidence))
    return results


def kv_experiment():
    pool_bytes = kv_payload_bytes(32, 8, 128, 1024)
    # One physical host allocation, two logical payload views. This is not GPU HBM telemetry.
    pool = np.empty(pool_bytes, dtype=np.uint8)
    threshold = 96 * 1024**2
    cases = []
    for tokens in (1024, 512):
        payload = pool[:kv_payload_bytes(32, 8, 128, tokens)]
        cases.append({"tokens": tokens, "effective_kv_payload_bytes": payload.nbytes,
                      "reserved_pool_bytes": pool.nbytes, "threshold_bytes": threshold,
                      "correct_payload_verdict": payload.nbytes > threshold,
                      "incorrect_pool_verdict": pool.nbytes > threshold})
    return {"scope": "host logical byte views, BF16-equivalent K/V payload; no BF16 inference or GPU measurement", "cases": cases}


def static_scaling(source, spec):
    cases = []
    for layers in (1, 2, 4, 8):
        modified = copy.deepcopy(spec)
        modified["config"]["num_layers"] = layers
        modified["weights"]["layers"] = [copy.deepcopy(spec["weights"]["layers"][0]) for _ in range(layers)]
        start = time.perf_counter_ns()
        ir = compile_source(source, modified)
        compile_ns = time.perf_counter_ns() - start
        start = time.perf_counter_ns()
        report = analyze(ir)
        analyze_ns = time.perf_counter_ns() - start
        cases.append({"layers": layers, "instructions": len(ir["instructions"]),
                      "logical_macs": report["logical_macs"],
                      "tensor_arena_bytes": report["tensor_plan"]["arena_bytes"],
                      "compile_ns": compile_ns, "analyze_ns": analyze_ns,
                      "zk_prove_ns": None, "zk_proof_bytes": None})
    return cases


def run_experiments(package_path, source, spec, policy, key, destination):
    result = {"schema": "zktee/experiments/v1", "attacks": run_attacks(package_path, policy, key),
              "kv_pool_counterexample": kv_experiment(), "static_scaling": static_scaling(source, spec),
              "zk_backend": "available-via-zk-prove; not used by this local-audit demo", "tee_backend": "unimplemented"}
    write_json(destination, result)
    return result
