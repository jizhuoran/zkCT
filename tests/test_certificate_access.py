"""Client cache correctness, including independently pinned policies."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from benchmarks.llama.access import FIELDS, check, lookup
from benchmarks.llama.overhead import estimate
from benchmarks.llama.run import run_host
from zktee.common import read_json
from zktee.zkproof import _environment


def descriptor(key):
    return json.dumps(dict(zip(FIELDS, key))).encode()


@pytest.mark.parametrize("base", [10, 25, 100])
def test_time_units_and_reuse_threshold(base):
    sample = dict(model="fixture", tokens=1, miss_ms_median=3, hit_batch_mean_us_median=5)
    row = estimate(sample, base)
    assert row["miss_pct"] == pytest.approx(300/base)
    assert row["hit_ms"] == pytest.approx(0.005)
    assert row["avg_100_pct"] == pytest.approx((3 + 99*0.005)/base)
    n = row["min_requests_below_1pct"]
    assert 3 + (n-1)*0.005 < n*base*0.01
    assert 3 + (n-2)*0.005 >= (n-1)*base*0.01


@pytest.mark.parametrize('index', range(len(FIELDS)))
def test_statement_mismatch_with_warm_cache(index):
    pinned = ('ab'*32, 'cd'*32, 128, 900, 1100)
    changed = list(pinned)
    changed[index] = '00'*32 if index < 2 else changed[index]+1
    changed = tuple(changed)
    cache = {pinned: object()}
    assert lookup(descriptor(pinned), pinned, cache) is cache[pinned]
    assert lookup(descriptor(changed), changed, cache) is None
    with pytest.raises(ValueError):
        lookup(descriptor(pinned), changed, cache)
    with pytest.raises(ValueError):
        lookup(descriptor(changed), pinned, cache)


@pytest.mark.skipif(not os.environ.get('ZKTEE_LLAMA_RUN'), reason='requires original Llama run')
def test_failed_verification_never_populates_cache():
    data = Path(os.environ['ZKTEE_LLAMA_RUN'])
    if read_json(data/'environment.json').get('checker') != 'optimized':
        pytest.skip('client microbenchmark uses the optimized Llama guest')
    a, b = read_json(data/'cases.json')[:2]
    env = _environment()
    image_id = run_host(env, 'identity')['image_id']
    key = image_id, a['expected']['commitment'], *a['limits']
    cache = {}

    def receipt(c):
        return data/f"{c['model']}-t{c['limits'][0]}"/'r1'/'receipt.bin'

    with pytest.raises(subprocess.CalledProcessError):
        check(descriptor(key), key, cache, receipt(b), env)
    assert not cache
    claim, elapsed = check(descriptor(key), key, cache, receipt(a), env)
    assert claim == a['expected'] and elapsed > 0
    assert check(descriptor(key), key, cache, None, env) == (claim, None)
