import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .analysis import check_policy
from .client import LocalAuditClient, public_statement, verify_production
from .common import ValidationError, canonical, read_json, write_json
from .executor import DevelopmentExecutor
from .experiments import run_experiments
from .package import build_package
from .protocol import executor_digest, new_key, nonce, save_key

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def demo(args):
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValidationError("output directory must be empty; choose a fresh --out path")
    source = Path(args.source).read_text()
    spec, policy = read_json(args.spec), read_json(args.policy)
    public = root / "public"
    public.mkdir()
    client_dir = root / "client"
    client_dir.mkdir()
    start = time.perf_counter_ns()
    meta = build_package(source, spec, root / "private")
    build_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    report = check_policy(meta["manifest"]["ir"], policy)
    audit_ns = time.perf_counter_ns() - start
    write_json(root / "private" / "local_audit.json", report)
    statement = public_statement(meta["commitment"], policy)
    write_json(public / "statement.json", statement)
    key = new_key()
    save_key(key, root / "private" / "development_key.pem")
    endpoint = DevelopmentExecutor(root / "private", meta["commitment"], key)
    pins = {"commitment": meta["commitment"], "public_key": endpoint.public_key,
            "executor_digest": executor_digest(), "policy": policy,
            "trust_note": "Synthetic demo pins provisioned locally. Production needs an independently trusted policy/model root and validated hardware evidence."}
    write_json(client_dir / "pins.json", pins)
    client = LocalAuditClient(root / "private", pins["commitment"], policy, pins["public_key"], pins["executor_digest"])
    client.check_statement(statement, policy)
    session_challenge, request_challenge = nonce(), nonce()
    session = endpoint.open_session(session_challenge)
    client.accept_session(session, session_challenge)
    tokens = np.arange(spec["input_length"], dtype=np.int64) % 4
    output, receipt = endpoint.infer(tokens, request_challenge)
    start = time.perf_counter_ns()
    result = client.verify_response(tokens, output, receipt, request_challenge)
    verify_ns = time.perf_counter_ns() - start
    write_json(public / "session.json", session)
    write_json(public / "receipt.json", receipt)
    write_json(client_dir / "challenges.json", {"session": session_challenge, "request": request_challenge})
    np.save(client_dir / "tokens.npy", tokens, allow_pickle=False)
    np.save(client_dir / "output.npy", output, allow_pickle=False)
    experiments = run_experiments(root / "private", source, spec, policy, key, root / "experiments.json")
    summary = {**result, "artifacts": str(root), "logical_macs": report["logical_macs"],
               "decoder_layers": report["structure"]["layers"],
               "referenced_weight_bytes": report["referenced_weight_bytes"],
               "planned_tensor_arena_bytes": report["tensor_plan"]["arena_bytes"],
               "reported_execution_accounting": receipt["payload"]["accounting"],
               "build_ns": build_ns, "local_audit_ns": audit_ns,
               "inference_ns": receipt["payload"]["elapsed_ns"], "receipt_verify_ns": verify_ns,
               "signed_receipt_json_bytes": len(canonical(receipt)),
               "zk_proof_bytes": None, "zk_prove_ns": None,
               "rejected_attacks": sum(a["rejected"] for a in experiments["attacks"]),
               "attack_count": len(experiments["attacks"])}
    write_json(root / "summary.json", summary)
    return summary


def verify(args):
    root = Path(args.run)
    statement = read_json(root / "public" / "statement.json")
    if args.require_production:
        return verify_production(statement, read_json(root / "public" / "session.json"))
    pins, challenges = read_json(root / "client" / "pins.json"), read_json(root / "client" / "challenges.json")
    client = LocalAuditClient(root / "private", pins["commitment"], pins["policy"], pins["public_key"], pins["executor_digest"])
    client.check_statement(statement, pins["policy"])
    client.accept_session(read_json(root / "public" / "session.json"), challenges["session"])
    return client.verify_response(np.load(root / "client" / "tokens.npy", allow_pickle=False),
                                  np.load(root / "client" / "output.npy", allow_pickle=False),
                                  read_json(root / "public" / "receipt.json"), challenges["request"])


def zk_command(args):
    from .zkproof import identity, inspect_relation, prove_static, verify_static
    if args.command == "zk-identity":
        return identity()
    policy = read_json(args.policy)
    if args.command == "zk-prove":
        return prove_static(args.package, policy, args.out, reveal_cost=args.reveal_cost)
    if args.command == "zk-check":
        return inspect_relation(args.package, policy, reveal_cost=args.reveal_cost, guest=args.guest)
    return verify_static(args.proof, args.commitment, policy, reveal_cost=args.reveal_cost)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Restricted-Python model IR: local audit and real static ZK proof; no GPU TEE.")
    commands = parser.add_subparsers(dest="command", required=True)
    d = commands.add_parser("demo", help="Build and run synthetic decoder; execute counterexamples")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("--source", default=str(EXAMPLES / "decoder.py"))
    d.add_argument("--spec", default=str(EXAMPLES / "model_spec.json"))
    d.add_argument("--policy", default=str(EXAMPLES / "policy.json"))
    v = commands.add_parser("verify", help="Re-audit PRIVATE bundle and check saved signatures/bindings")
    v.add_argument("run")
    v.add_argument("--require-production", action="store_true", help="Refuse missing real ZK/TEE backends")
    commands.add_parser("zk-identity", help="Show the locally compiled, trusted analyzer image ID")
    for name in ("zk-prove", "zk-verify", "zk-check"):
        z = commands.add_parser(name, help="Static IR legality and cost proof" if name != "zk-check" else "Diagnostic native/guest execution; NOT a proof")
        z.add_argument("--policy", required=True, help="Client-owned policy JSON")
        z.add_argument("--reveal-cost", action="store_true", help="Publicly disclose exact cost; default only proves thresholds")
        if name == "zk-verify":
            z.add_argument("--proof", required=True)
            z.add_argument("--commitment", required=True, help="Client-pinned model commitment")
        else:
            z.add_argument("--package", required=True, help="Private model package, only used by prover")
        if name == "zk-prove":
            z.add_argument("--out", required=True, help="Fresh public proof directory")
        if name == "zk-check":
            z.add_argument("--guest", action="store_true", help="Execute actual zkVM guest without generating a seal")
    args = parser.parse_args(argv)
    try:
        result = {"demo": demo, "verify": verify}.get(args.command, zk_command)(args)
    except (ValidationError, OSError, KeyError, TypeError) as exc:
        print(f"zktee: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
