"""Serial CPU certificates for native-shape comparisons. Never executes upstream software."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import secrets
import subprocess
import time

from benchmarks.llama.run import cpu_env, run_host
from zktee.common import write_json
from zktee.ir import require
from .workload import compile_graph, suite


def make_cases(env, out, repetitions, threads, short_inputs=False):
    flag, models, matrix = suite(short_inputs)
    out.mkdir(parents=True, exist_ok=False)
    private = out / 'private'
    private.mkdir(mode=0o700)
    identity = run_host(env, flag, 'identity')
    cpu = next(l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
               if l.startswith('model name'))
    write_json(out/'environment.json', dict(identity, cpu=cpu, threads=threads, repetitions=repetitions,
               affinity=sorted(os.sched_getaffinity(0)), backend='local IPC CPU composite STARK',
               r0vm=subprocess.check_output([env['RISC0_SERVER_PATH'], '--version'], text=True).strip(),
               rss_sample_ms=20, profiles=models, short_inputs=short_inputs,
               scope='logical shape graph, not baseline execution'))
    salts = {name: secrets.token_bytes(32) for name in models}
    cases = []
    for name, t in matrix:
        start = time.perf_counter()
        raw, claims = compile_graph(name, t, salts[name])
        seconds = time.perf_counter()-start
        path = private/f'{name}.bin'
        if not path.exists():
            path.write_bytes(raw)
        require(path.read_bytes() == raw, 'IR depends on length')
        limits = [t, claims['logical_macs'], claims['peak_live_elements']]
        trial = run_host(env, flag, 'execute', path, *limits, '-')
        require(trial['journal'] == claims and trial['image_id'] == identity['image_id'], 'guest mismatch')
        cases.append(dict(model=name, limits=limits, expected=claims, execution=trial, ir_bytes=len(raw),
                          graph_and_reference_s=seconds))
        print(name, t, trial['user_cycles'], trial['total_cycles'], 'cycles', flush=True)
    write_json(out/'cases.json', cases)
    return cases


def run(out, repetitions, threads, short_inputs=False):
    env = cpu_env(threads)
    flag, _, _ = suite(short_inputs)
    cases = make_cases(env, out, repetitions, threads, short_inputs)
    for rep in range(1, repetitions+1):
        order = cases.copy()
        random.Random(20261212+rep).shuffle(order)
        for case in order:
            name, t = case['model'], case['limits'][0]
            folder = out/f'{name}-t{t}'/f'r{rep}'
            folder.mkdir(parents=True)
            receipt = folder/'receipt.bin'
            proof = run_host(env, flag, 'prove', out/'private'/f'{name}.bin',
                             *case['limits'], receipt, measure=True)
            check = run_host(env, flag, 'verify', receipt, *case['limits'],
                             case['expected']['commitment'])
            require(proof['mode'] == 'composite-stark' and check['mode'] == 'verified'
                    and check['journal'] == proof['journal'] == case['expected']
                    and check['image_id'] == proof['image_id'] == case['execution']['image_id'], 'bad proof')
            write_json(folder/'metrics.json', dict(proof, model=name, rep=rep,
                       verify_seconds=check['verify_seconds'],
                       receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()))
            print(f"{rep} {name}@{t}  {proof['prove_seconds']:.3f}s  verified", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=24)
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--short-inputs', action='store_true', help='GPT-J and Llama-2 short-input profiles')
    args = p.parse_args()
    require(args.threads > 0 and args.repetitions > 0, 'bad experiment settings')
    run(args.out, args.repetitions, args.threads, args.short_inputs)
