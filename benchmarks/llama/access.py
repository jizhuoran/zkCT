"""Client-side static certificate checks only. No inference or attestation."""
import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

from zktee.common import read_json, write_json
from zktee.ir import require
from zktee.zkproof import _environment
from .amortize import write_csv
from .run import run_host

FIELDS = ('image_id', 'commitment', 'tokens', 'min_logical_macs', 'max_tensor_arena_bytes')


def lookup(encoded, pinned, cache):
    # The local policy comes from the caller. A peer cannot select a cached
    # statement using its own version, input length or limits.
    offered = json.loads(encoded)
    require(isinstance(offered, dict) and len(offered) == len(FIELDS), 'bad descriptor')
    key = tuple(offered.get(k) for k in FIELDS)
    require(key == pinned and all(type(v) is int for v in key[2:]), 'statement mismatch')
    return cache.get(key)


def check(encoded, pinned, cache, receipt, env):
    prior = lookup(encoded, pinned, cache)
    if prior is not None:
        return prior, None
    image_id, root, t, mac, arena = pinned
    checked = run_host(env, 'verify', receipt, t, mac, arena, root)
    require(checked['mode'] == 'verified' and checked['image_id'] == image_id, 'wrong verifier')
    cache[pinned] = checked['journal']
    return cache[pinned], checked['verify_seconds']


def run(source, out, repetitions, batch):
    require(repetitions >= 20 and batch > 0, 'too few iterations')
    env = _environment()
    image_id = run_host(env, 'identity')['image_id']
    cases = {(c['model'], c['limits'][0]): c for c in read_json(source/'cases.json')}
    fixtures, cache, records, hashes = {}, {}, [], {}
    for model, t in cases:
        case = cases[model, t]
        require(case['execution']['image_id'] == image_id, 'wrong original image')
        pins = (image_id, case['expected']['commitment'], *case['limits'])
        descriptor = json.dumps(dict(zip(FIELDS, pins)), separators=(',', ':')).encode()
        files = []
        for rep in range(1, 4):
            path = source/f'{model}-t{t}'/f'r{rep}'/'receipt.bin'
            key = str(path.relative_to(source))
            hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            require(hashes[key] == read_json(path.with_name('metrics.json'))['receipt_sha256'],
                    'receipt changed')
            # Warm the filesystem and verify each receipt before timed trials.
            cache.pop(pins, None)
            journal, _ = check(descriptor, pins, cache, path, env)
            require(journal == case['expected'], 'wrong public values')
            files.append(path)
        fixtures[model, t] = (pins, descriptor, files, case['expected'])

    rng = random.Random(20261212)
    start = time.perf_counter_ns
    for i in range(repetitions):
        order = list(cases)
        rng.shuffle(order)
        for model, t in order:
            pins, descriptor, files, expected = fixtures[model, t]
            rep = i % len(files)
            path = files[rep]
            cache.pop(pins, None)
            begin = start()
            claim, verify_s = check(descriptor, pins, cache, path, env)
            miss_ns = start()-begin
            require(claim == expected and verify_s is not None, 'miss failed')
            begin = start()
            for _ in range(batch):
                cached, elapsed = check(descriptor, pins, cache, path, env)
            hit_ns = start()-begin
            require(cached == expected and elapsed is None, 'cache miss in warm path')
            records.append(dict(model=model, tokens=t, trial=i+1, receipt_rep=rep+1,
                                miss_ms=miss_ns/1e6, verify_ms=verify_s*1000,
                                hit_batch_mean_us=hit_ns/(batch*1000),
                                descriptor_bytes=len(descriptor), receipt_bytes=path.stat().st_size))
    rows = []
    for model, t in cases:
        group = [r for r in records if (r['model'], r['tokens']) == (model, t)]
        row = dict(model=model, tokens=t, misses=len(group), hits=len(group)*batch,
                   descriptor_bytes=group[0]['descriptor_bytes'], receipt_bytes=group[0]['receipt_bytes'])
        for field in ('miss_ms', 'verify_ms', 'hit_batch_mean_us'):
            values = sorted(r[field] for r in group)
            row[field+'_median'] = statistics.median(values)
            row[field+'_p95'] = values[math.ceil(.95*len(values))-1]
        rows.append(row)
        print(row)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'trials.csv', records)
    write_csv(out/'summary.csv', rows)
    cpu = next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
               if l.startswith('model name'))
    write_json(out/'environment.json', dict(cpu=cpu, image_id=image_id, kernel=platform.release(),
               python=platform.python_version(), repetitions=repetitions, hits_per_batch=batch,
               scope='local JSON descriptor and static receipt, warm filesystem, no network/TEE/inference',
               receipt_sha256=hashes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--repetitions', default=100, type=int)
    parser.add_argument('--batch', default=1000, type=int)
    args = parser.parse_args()
    run(args.source, args.out, args.repetitions, args.batch)
