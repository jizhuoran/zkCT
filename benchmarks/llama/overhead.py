"""Estimate added time to first token from local static certificate checks."""
import argparse
from math import floor
from pathlib import Path

from .amortize import read_csv, write_csv

def estimate(sample, base_ms):
    """One local miss per N requests. Only the hit column assumes a warm cache throughout."""
    miss = float(sample['miss_ms_median'])
    hit = float(sample['hit_batch_mean_us_median']) / 1000
    result = dict(model=sample['model'], tokens=int(sample['tokens']), base_ttft_ms=base_ms,
                  miss_ms=miss, hit_ms=hit, miss_pct=100*miss/base_ms, hit_pct=100*hit/base_ms)
    for n in (10, 100, 1000):
        mean = (miss + (n-1)*hit) / n
        result[f'avg_{n}_pct'] = 100*mean/base_ms
    budget = .01*base_ms
    result['min_requests_below_1pct'] = (
        max(1, floor((miss-hit)/(budget-hit))+1) if hit < budget else None)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='output of benchmarks.llama.access')
    parser.add_argument('--base-ms', nargs='+', type=float, required=True, help='baseline latency scenarios')
    args = parser.parse_args()
    if not all(b > 0 for b in args.base_ms):
        parser.error('expected positive latencies')
    samples = read_csv(args.data/'summary.csv')
    write_csv(args.data/'sensitivity.csv', [estimate(r, b) for r in samples for b in args.base_ms])
