"""Re-verify every receipt, check the matrix for omissions, and export measurements."""

import argparse
import csv
import hashlib
import statistics
from dataclasses import asdict
from pathlib import Path

from zktee.common import read_json
from zktee.ir import require
from zktee.zkproof import _environment
from . import ling as ling_ir, program as dense_ir
from .run import fixtures, verify_case


def export(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, depth_probe=False, *, width=False, width_context=False, trace_probe=False, published_large=False, ling=False):
    meta = read_json(out / "environment.json")
    checker = meta.get("checker", "baseline")  # Original runs predate checker selection.
    wide = width or width_context
    ir = ling_ir if ling else dense_ir
    require(checker in ("baseline", "optimized", "wide", "ling") and (checker == "ling") == ling and (checker == "wide") == wide
            and (not (trace_probe or published_large) or checker == "optimized"), "wrong checker for experiment")
    if ling:
        require(meta["revision"] == ling_ir.REVISION and meta["relation"] == ir.DOMAIN[:-1].decode(),
                "unexpected Ling source revision or relation")
    require(meta["repetitions"] >= 1, "empty experiment")
    cases = read_json(out / "cases.json")
    env = _environment()  # No r0vm process or private input required to verify.
    configs = fixtures(depth_probe, width=width, width_context=width_context,
                       trace_probe=trace_probe, published_large=published_large, ling=ling)
    require(meta["configs"] == {name: asdict(m) for name, (m, _) in configs.items()}, "wrong model settings")
    matrix = [(name, t) for name, (_, lengths) in configs.items() for t in lengths]
    require([(c["model"], c["limits"][0]) for c in cases] == matrix, "missing or reordered case")
    rows, summary, pins = [], [], {}
    for case in cases:
        name, (t, mac, arena) = case["model"], case["limits"]
        expected = case["expected"]
        root = expected["commitment"]
        require(pins.setdefault(name, root) == root, "changed model across lengths")
        # Verification works without private inputs. If retained, also audit which
        # salted IR the benchmark actually certified against the named fixture.
        private = out / "private" / f"{name}.bin"
        salt = private.read_bytes()[:32] if private.exists() else bytes(32)
        program, reference = ir.compile_program(configs[name][0], t, salt)
        require(case["ir_bytes"] == len(program), "wrong IR length")
        if private.exists():
            require(program == private.read_bytes() and ir.commitment(program) == root, "wrong fixture")
        require(reference.items() <= expected.items() and mac == reference["logical_macs"]
                and arena == reference["tensor_arena_bytes"], "wrong resource values")
        group = []
        for rep in range(1, meta["repetitions"] + 1):
            folder = out / f"{name}-t{t}" / f"r{rep}"
            receipt = folder / "receipt.bin"
            sample = read_json(folder / "metrics.json")
            verified = verify_case(env, case, receipt, baseline=checker == "baseline", wide=wide, ling=ling)
            require(sample["model"] == name and sample["rep"] == rep
                    and sample["journal"] == verified["journal"]
                    and sample["image_id"] == verified["image_id"] == meta["image_id"]
                    and sample["proof_bytes"] == verified["proof_bytes"]
                    and sample["receipt_sha256"] == hashlib.sha256(receipt.read_bytes()).hexdigest(),
                    "receipt or sample mismatch")
            stats = sample["stats"]
            require(all(stats[k] == case["execution"][k] for k in ("user_cycles", "total_cycles", "segments"))
                    and sum(stats[k] for k in ("user_cycles", "paging_cycles", "reserved_cycles")) == stats["total_cycles"],
                    "inconsistent cycle accounting")
            row = dict(model=name, **expected, ir_bytes=case["ir_bytes"], **stats,
                       proof_bytes=sample["proof_bytes"])
            if group:
                require(row.items() <= group[0].items(), "inconsistent measurements for fixed statement")
            group.append(dict(**row, rep=rep, prove_s=sample["prove_seconds"],
                              verify_ms=1000 * sample["verify_seconds"],
                              peak_rss_mib=sample["sampled_tree_peak_rss_bytes"] / 2**20,
                              wall_s=sample["host_wall_seconds"], receipt_sha256=sample["receipt_sha256"]))
        rows.extend(group)
        for key in ("prove_s", "verify_ms", "peak_rss_mib"):
            values = [g[key] for g in group]
            row[key + "_median"] = statistics.median(values)
            row[key + "_min"] = min(values)
            row[key + "_max"] = max(values)
        summary.append(dict(**row, repetitions=len(group)))
    export(out / "samples.csv", rows)
    export(out / "summary.csv", summary)
    print(f"Verified {len(rows)} receipts, {len(summary)} cases, {len(set(pins.values()))} IR commitments")
    for row in summary:
        print(f"{row['model']:12} {row['tokens']:4} tokens  {row['logical_macs']/1e12:8.3f} TMAC  "
              f"{row['prove_s_median']:.3f} s  {row['verify_ms_median']:.2f} ms  "
              f"{row['peak_rss_mib_median']:.1f} MiB  {row['user_cycles']:,} user cycles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--depth-probe", action="store_true")
    suite.add_argument("--width", action="store_true")
    suite.add_argument("--width-context", action="store_true")
    suite.add_argument("--trace-probe", action="store_true")
    suite.add_argument("--ling", action="store_true")
    suite.add_argument("--published-large", action="store_true")
    args = parser.parse_args()
    summarize(args.out, args.depth_probe, width=args.width, width_context=args.width_context,
              trace_probe=args.trace_probe, published_large=args.published_large, ling=args.ling)
