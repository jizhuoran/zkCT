"""Serial CPU measurements. Run from the repository root with python -m benchmarks.llama.run."""

import argparse
import hashlib
import json
import os
import platform
import random
import secrets
import shutil
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

from zktee.common import write_json
from zktee.ir import require
from zktee.zkproof import _environment
from . import ling as ling_ir, program
from .program import MODELS, PUBLISHED_LARGE, Model

BIN = Path(__file__).resolve().parents[2] / "zk/target/release/zktee-llama"


def fixtures(depth_probe=False, *, width=False, width_context=False, trace_probe=False, published_large=False, ling=False):
    require(sum((depth_probe, width, width_context, trace_probe, published_large, ling)) <= 1, "select one experiment")
    if ling:
        return {name: (m, m.lengths) for name, m in ling_ir.MODELS.items()}
    if published_large:
        return {name: (m, m.lengths) for name, m in PUBLISHED_LARGE.items()}
    if width or width_context:
        # Fixed 126-block graph. 16384 matches the 405B dimensions in
        # arXiv:2407.21783, Table 3. No claim about Llama 3.1 scaled RoPE.
        widths = (16384, 26624) if width_context else (4096, 8192, 12288, 16384, 20480, 26624)
        lengths = (512, 2048, 8192) if width_context else (128,)
        return {f"width-d{d}": (Model(126, d, 13*d//4, d//128, 8, 128256, 500000, 8192), lengths)
                for d in widths}
    if trace_probe:
        return {"llama-3-8b": (MODELS["llama-3-8b"], tuple(range(32, 993, 32)))}
    if depth_probe:
        # Synthetic controls on either side of the observed 2^16 boundary.
        return {f"synthetic-d4096-l{n}": (replace(MODELS["llama-3-8b"], layers=n), (8192,))
                for n in (24, 25)}
    return {name: (m, m.lengths) for name, m in MODELS.items()}


def cpu_env(threads):
    env = _environment()
    require(not env.get("RISC0_DEV_MODE"), "unset RISC0_DEV_MODE")
    vm = shutil.which("r0vm", path=env["PATH"])
    require(vm is not None, "r0vm missing")
    return dict(env, RISC0_SERVER_PATH=vm, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))


def run_host(env, *args, measure=False, baseline=False, wide=False, ling=False):
    require(sum((baseline, wide, ling)) <= 1, "multiple checkers selected")
    flags = ["--baseline"] if baseline else ["--wide"] if wide else ["--ling"] if ling else []
    cmd = [str(BIN), *flags, *map(str, args)]
    if not measure:
        return json.loads(subprocess.check_output(cmd, env=env))
    import psutil
    peak = 0
    start = time.monotonic()
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE) as p:
        host = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                family = [host, *host.children(recursive=True)]
                peak = max(peak, sum(c.memory_info().rss for c in family))
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.02)
        raw = p.communicate()[0]
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd)
    require(peak > 0, "missing RSS sample")
    return {**json.loads(raw), "sampled_tree_peak_rss_bytes": peak,
            "host_wall_seconds": time.monotonic() - start}


def prepare(out, env, threads, repetitions, matrix, baseline=False, reuse_from=None, *, wide=False, ling=False):
    out.mkdir(parents=True, exist_ok=False)
    private = out / "private"
    private.mkdir(mode=0o700)
    identity = run_host(env, "identity", baseline=baseline, wide=wide, ling=ling)
    ir = ling_ir if ling else program
    meta = dict(**identity, threads=threads, repetitions=repetitions,
                checker="ling" if ling else "baseline" if baseline else "wide" if wide else "optimized",
                cpu=next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                         if x.startswith("model name")), affinity=sorted(os.sched_getaffinity(0)),
                machine=platform.platform(), r0vm=subprocess.check_output(
                    [env["RISC0_SERVER_PATH"], "--version"], text=True).strip(),
                backend="local IPC CPU composite STARK", rss_sample_ms=20,
                batch=1, mode="prefill", prefix_tokens=0, dtype="bf16", logits="all positions",
                scope="static shape IR only, no weight values or forward evaluation",
                configs={name: asdict(m) for name, (m, _) in matrix.items()})
    if ling:
        meta.update(router="FP32 logits and correction bias, BF16 stored matrices",
                    source="inclusionAI/Ling-1T", revision=ling_ir.REVISION)
    write_json(out / "environment.json", meta)
    cases = []
    for name, (m, lengths) in matrix.items():
        prior = (reuse_from / "private" / f"{name}.bin").read_bytes() if reuse_from else None
        salt = prior[:32] if prior is not None else secrets.token_bytes(32)
        path = private / f"{name}.bin"
        for t in lengths:
            start = time.perf_counter()
            raw, reference = ir.compile_program(m, t, salt)
            compile_seconds = time.perf_counter() - start
            require(prior is None or raw == prior, "fixture differs from previous private IR")
            if not path.exists():
                path.write_bytes(raw)
            require(path.read_bytes() == raw, "context changed the committed IR")
            limits = [t, reference["logical_macs"], reference["tensor_arena_bytes"]]
            expected = dict(**reference, commitment=ir.commitment(raw), tokens=t,
                            min_logical_macs=limits[1], max_tensor_arena_bytes=limits[2])
            trial = run_host(env, "execute", path, *limits, "-", baseline=baseline, wide=wide, ling=ling)
            require(trial["journal"] == expected and trial["image_id"] == identity["image_id"],
                    "guest disagrees with expanded AST reference")
            cases.append(dict(model=name, limits=limits, expected=expected, ir_bytes=len(raw),
                              compile_and_oracle_seconds=compile_seconds, execution=trial))
    write_json(out / "cases.json", cases)
    print(f"{len(cases)} guest prechecks matched Python", flush=True)
    return cases


def verify_case(env, case, receipt, baseline=False, *, wide=False, ling=False):
    expected = case["expected"]
    result = run_host(env, "verify", receipt, *case["limits"], expected["commitment"],
                      baseline=baseline, wide=wide, ling=ling)
    require(result["mode"] == "verified" and result["journal"] == expected, "wrong authenticated costs")
    require(result["image_id"] == case["execution"]["image_id"], "image changed")
    return result


def run(out, threads, repetitions, depth_probe=False, baseline=False, reuse_from=None,
        *, width=False, width_context=False, trace_probe=False, published_large=False, ling=False):
    wide = width or width_context
    require(not (baseline and (wide or trace_probe or published_large or ling)), "wrong checker for experiment")
    require(not width_context or reuse_from is not None, "reuse the 128-token IR via --reuse-from")
    env = cpu_env(threads)
    configs = fixtures(depth_probe, width=width, width_context=width_context,
                       trace_probe=trace_probe, published_large=published_large, ling=ling)
    cases = prepare(out, env, threads, repetitions, configs, baseline, reuse_from, wide=wide, ling=ling)
    for rep in range(1, repetitions + 1):
        order = cases.copy()
        random.Random(20261212 + rep).shuffle(order)
        for case in order:
            name, t = case["model"], case["limits"][0]
            folder = out / f"{name}-t{t}" / f"r{rep}"
            folder.mkdir(parents=True)
            receipt = folder / "receipt.bin"
            proof = run_host(env, "prove", out / "private" / f"{name}.bin", *case["limits"],
                             receipt, measure=True, baseline=baseline, wide=wide, ling=ling)
            verified = verify_case(env, case, receipt, baseline=baseline, wide=wide, ling=ling)
            require(proof["journal"] == verified["journal"] and proof["proof_bytes"] == verified["proof_bytes"]
                    and proof["mode"] == "composite-stark", "prover/verification mismatch")
            metrics = {**proof, "model": name, "rep": rep, "verify_seconds": verified["verify_seconds"],
                       "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
            write_json(folder / "metrics.json", metrics)
            print(f"{rep}/{repetitions} {name}@{t}: verified in {verified['verify_seconds']*1000:.2f} ms, "
                  f"proved in {proof['prove_seconds']:.3f} s, {proof['proof_bytes']} B", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--repetitions", type=int, default=3)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--depth-probe", action="store_true", help="separate synthetic 24/25-layer comparison")
    suite.add_argument("--ling", action="store_true", help="Ling-1T fixed top-8 MoE prefill")
    suite.add_argument("--published-large", action="store_true", help="Mistral Large 2407 and Llama 3.1 405B")
    suite.add_argument("--width", action="store_true", help="legacy synthetic width control")
    suite.add_argument("--width-context", action="store_true", help="legacy synthetic context control")
    suite.add_argument("--trace-probe", action="store_true", help="31 exact 8B prefill lengths")
    parser.add_argument("--baseline", action="store_true", help="run the original checker")
    parser.add_argument("--reuse-from", type=Path, help="reuse identical salted IR from a previous local run")
    args = parser.parse_args()
    require(args.threads >= 1 and args.repetitions >= 1, "invalid experiment settings")
    run(args.out, args.threads, args.repetitions, args.depth_probe, args.baseline, args.reuse_from,
        width=args.width, width_context=args.width_context, trace_probe=args.trace_probe,
        published_large=args.published_large, ling=args.ling)
