"""Re-verify local STARKs and summarize freshly generated certificates."""
import argparse
import hashlib
from pathlib import Path
from statistics import median

from benchmarks.llama.run import run_host
from benchmarks.llama.summarize import export
from zktee.common import read_json
from zktee.ir import require
from zktee.zkproof import _environment
from .workload import compile_graph, suite

def verify(out):
    env = _environment()
    meta = read_json(out/'environment.json')
    flag, models, matrix = suite(meta.get('short_inputs', False))
    ident = run_host(env, flag, 'identity')
    require(ident.items() <= meta.items() and meta['repetitions'] > 0, 'wrong guest or trial count')
    require(meta['profiles'] == {n: [list(h), list(ts)] for n, (h, ts) in models.items()},
            'wrong profile definitions')
    cases = read_json(out/'cases.json')
    require([(c['model'], c['limits'][0]) for c in cases] == matrix, 'incomplete matrix')
    all_samples, summary, pins = [], [], {}
    for case in cases:
        model, t = case['model'], case['limits'][0]
        path = out/'private'/f'{model}.bin'
        data = path.read_bytes() if path.exists() else None
        ir, claims = compile_graph(model, t, data[:32] if data is not None else bytes(32))
        root = case['expected']['commitment']
        if data is not None:
            require(data == ir and root == claims['commitment'], 'private input changed')
        claims['commitment'] = root
        require(pins.setdefault(model, root) == root and case['expected'] == claims
                and case['ir_bytes'] == len(ir) and case['execution']['journal'] == claims
                and case['execution']['image_id'] == ident['image_id'], 'changed statement')
        require(case['limits'] == [t, claims['logical_macs'], claims['peak_live_elements']], 'wrong policy')
        group = []
        for rep in range(1, meta['repetitions']+1):
            folder = out/f'{model}-t{t}'/f'r{rep}'
            sample = read_json(folder/'metrics.json')
            receipt = folder/'receipt.bin'
            check = run_host(env, flag, 'verify', receipt, *case['limits'], root)
            require(sample['mode'] == 'composite-stark' and check['mode'] == 'verified'
                    and sample['rep'] == rep and sample['model'] == model
                    and check['image_id'] == sample['image_id'] == ident['image_id']
                    and check['journal'] == sample['journal'] == claims
                    and check['proof_bytes'] == sample['proof_bytes']
                    and sample['receipt_sha256'] == hashlib.sha256(receipt.read_bytes()).hexdigest(),
                    'receipt mismatch')
            stats = sample['stats']
            require(all(stats[k] == case['execution'][k] for k in ('user_cycles','total_cycles','segments'))
                    and stats['total_cycles'] == sum(stats[k] for k in
                    ('user_cycles','paging_cycles','reserved_cycles')), 'cycle mismatch')
            fixed = dict(model=model, **claims, ir_bytes=len(ir), **stats, proof_bytes=check['proof_bytes'],
                         graph_and_reference_s=case['graph_and_reference_s'])
            require(not group or fixed.items() <= group[0].items(), 'inconsistent fixed fields')
            group.append(dict(fixed, rep=rep, prove_s=sample['prove_seconds'],
                              verify_ms=sample['verify_seconds']*1000,
                              peak_rss_mib=sample['sampled_tree_peak_rss_bytes']/2**20,
                              host_wall_s=sample['host_wall_seconds'], receipt_sha256=sample['receipt_sha256']))
        all_samples.extend(group)
        row = dict(fixed, repetitions=len(group))
        for field in ('prove_s','verify_ms','peak_rss_mib','host_wall_s'):
            values = [g[field] for g in group]
            for fn in (min, median, max):
                row[field+'_'+fn.__name__] = fn(values)
        summary.append(row)
        print(f"{model} {t}: {row['prove_s_median']:.3f}s  {row['verify_ms_median']:.2f}ms "
              f"{row['peak_rss_mib_median']:.1f}MiB {row['proof_bytes']}B")
    export(out/'samples.csv', all_samples)
    export(out/'summary.csv', summary)
    print(f'{len(all_samples)} receipts verified for {len(pins)} commitments')
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    verify(p.parse_args().out)
