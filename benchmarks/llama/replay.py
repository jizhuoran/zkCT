"""Exact-certificate reuse for deterministic synthetic 8B prefill requests.

The server counts one proof per distinct statement. A client gets an
independent verification cache. Never silently round an input to a bucket.
"""
import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from zktee.common import read_json
from zktee.ir import require
from zktee.zkproof import _environment
from .access import FIELDS, check
from .amortize import read_csv, write_csv
from .program import MODELS, commitment, compile_program
from .run import run_host
from .summarize import summarize

MODEL = 'llama-3-8b'
LENGTHS = {
    'fixed': (512,),
    'four': (128, 384, 640, 896),
    'grid': tuple(range(32, 993, 32)),
    'integers': tuple(range(32, 993)),
}
SEED = 20261213
CLIENTS = 10


def requests():
    """Match total tokens exactly. Use the same draws and permutation across scenarios."""
    rng = random.Random(SEED)
    draws = [rng.random() for _ in range(500)]
    order = list(range(1000))
    rng.shuffle(order)
    for name, support in LENGTHS.items():
        first = [support[int(u*len(support))] for u in draws]
        population = first + [1024-t for t in first]
        yield name, [population[i] for i in order]


def statements(source, env, lengths):
    # Recompile the same salted graph at every visited length and cross-check
    # every unmeasured statement with the actual guest before using a proxy.
    meta = read_json(source/'environment.json')
    image = run_host(env, 'identity')['image_id']
    require(meta['checker'] == 'optimized' and meta['image_id'] == image, 'wrong checker')
    path = source/'private'/f'{MODEL}.bin'
    raw = path.read_bytes()
    root = commitment(raw)
    samples = read_csv(source/'summary.csv')
    observed = {int(r['tokens']): r for r in samples}
    require(set(observed) == set(LENGTHS['grid']) and len(samples) == len(observed),
            'incomplete calibration grid')
    require(all(r['model'] == MODEL and r['commitment'] == root for r in samples),
            'mixed release')
    cycle_counts = {int(r['total_cycles']) for r in samples}
    require(len(cycle_counts) == 1, 'grid spans multiple cycle classes')
    unit = median(float(r['prove_s_median']) for r in samples)
    verify = median(float(r['verify_ms_median']) for r in samples)
    cases = {}
    for t in sorted(lengths):
        program, cost = compile_program(MODELS[MODEL], t, raw[:32])
        require(program == raw, 'input length changed program')
        pins = image, root, t, cost['logical_macs'], cost['tensor_arena_bytes']
        claim = dict(**cost, commitment=root, tokens=t, min_logical_macs=pins[3],
                     max_tensor_arena_bytes=pins[4])
        trial = run_host(env, 'execute', path, *pins[2:], '-')
        require(trial['image_id'] == image and trial['journal'] == claim,
                'wrong authenticated statement')
        require(trial['segments'] == 1 and trial['total_cycles'] in cycle_counts,
                'cannot apply one-segment timing model')
        r = observed.get(t)
        if r:
            require(all(int(r[k]) == v for k, v in claim.items() if k != 'commitment'),
                    'measured policy mismatch')
            require(int(r['user_cycles']) == trial['user_cycles'] and
                    int(r['total_cycles']) == trial['total_cycles'] and int(r['segments']) == 1,
                    'inconsistent cycle count')
        cases[t] = dict(key=pins, claim=claim, measured=r is not None,
                        prove_s=float(r['prove_s_median']) if r else unit,
                        verify_ms=float(r['verify_ms_median']) if r else verify,
                        user_cycles=trial['user_cycles'], total_cycles=trial['total_cycles'],
                        segments=trial['segments'])
    return cases


def replay(name, lengths, cases, clients=CLIENTS):
    """Cold caches at the start of each scenario, no evictions within a trace."""
    seen, verified = set(), set()
    proof_s = verify_ms = 0.
    estimated = 0
    for i, t in enumerate(lengths, 1):
        case = cases[t]
        key = case['key']
        client = (i-1) % clients
        require(key[2] == t, 'must use exact length')
        new = key not in seen
        cold = (client, key) not in verified
        if new:
            seen.add(key)
            proof_s += case['prove_s']
            estimated += int(not case['measured'])
        if cold:
            verified.add((client, key))
            verify_ms += case['verify_ms']
        yield dict(scenario=name, requests=i, tokens=t, client_id=client,
                   server_miss=int(new), client_miss=int(cold), certificates=len(seen),
                   projected_certificates=estimated, hit_pct=100*(i-len(seen))/i,
                   total_prove_s=proof_s, prove_ms_per_request=proof_s*1000/i,
                   client_verifications=len(verified), client_hit_pct=100*(i-len(verified))/i,
                   estimated_verify_ms_per_request=verify_ms/i)


def client_trial(name, sequence, cases, source, env):
    """Re-verify actual local receipts for all clients; no proxy or network here."""
    caches = [{} for _ in range(CLIENTS)]
    fixtures = {}
    for t in set(sequence):
        case = cases[t]
        require(case['measured'], 'cannot time a missing receipt')
        key = case['key']
        encoded = json.dumps(dict(zip(FIELDS, key)), separators=(',', ':')).encode()
        fixtures[t] = (encoded, key, source/f'{MODEL}-t{t}'/'r1'/'receipt.bin')
    for i, t in enumerate(sequence):
        user = i % CLIENTS
        data, key, path = fixtures[t]
        start = perf_counter_ns()
        claim, verify_s = check(data, key, caches[user], path, env)
        ns = perf_counter_ns()-start
        require(claim == cases[t]['claim'], 'unexpected cached statement')
        yield dict(scenario=name, requests=i+1, tokens=t, client_id=user,
                   client_miss=int(verify_s is not None), local_check_ns=ns,
                   verify_seconds=verify_s if verify_s is not None else '')


def run(source, out):
    summarize(source, trace_probe=True)
    env = _environment()
    traces = dict(requests())
    cases = statements(source, env, set().union(*traces.values()))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/'statements.csv', [
        {**dict(zip(FIELDS, c['key'])), **{k:v for k,v in c.items() if k not in ('key','claim')}}
        for c in cases.values()])
    trace, timed, totals = [], [], []
    for name, lengths in traces.items():
        result = list(replay(name, lengths, cases))
        trace.extend(result)
        last = result[-1]
        local_ms = None
        if not last['projected_certificates']:
            actual = list(client_trial(name, lengths, cases, source, env))
            require(all(a['client_miss'] == b['client_miss'] for a,b in zip(actual, result, strict=True)),
                    'measured and predicted client cache states differ')
            local_ms = sum(r['local_check_ns'] for r in actual)/1e6/len(lengths)
            timed.extend(actual)
        totals.append({**{k:v for k,v in last.items() if k not in
                          ('tokens','client_id','client_miss','server_miss')},
                       'mean_tokens':sum(lengths)/len(lengths), 'clients':CLIENTS,
                       'measured_local_check_ms_per_request':local_ms})
        print(totals[-1], flush=True)
    write_csv(out/'replay.csv', trace)
    write_csv(out/'client_trials.csv', timed)
    write_csv(out/'reuse.csv', totals)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='completed --trace-probe run with private IR')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.source, args.out)
