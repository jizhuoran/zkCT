"""Recompute the Llama amortization study from existing CPU samples only."""
import argparse
import csv
import json
from dataclasses import asdict
from math import floor
from pathlib import Path
from statistics import median

POINTS = [('llama-3-8b', 128), ('llama-3-8b', 8192), ('llama-3-70b', 128)]
DEFAULT = Path('runs/optimized')


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(cases):
    # These are single host timings. Do not mix in the one-off guest execution precheck.
    return [dict(model=c['model'], tokens=c['limits'][0], commitment=c['expected']['commitment'],
                 compile_and_oracle_seconds=c['compile_and_oracle_seconds'])
            for c in json.loads(cases.read_text()) if (c['model'], c['limits'][0]) in POINTS]


def observed(samples, prep):
    rows = []
    for model, t in POINTS:
        def matches(row):
            return row['model'] == model and int(row['tokens']) == t
        setup, = filter(matches, prep)
        runs = list(filter(matches, samples))
        if sorted(int(r['rep']) for r in runs) != [1, 2, 3]:
            raise ValueError(f'Expected three samples for {model}@{t}')
        if any(r['commitment'] != setup['commitment'] for r in runs):
            raise ValueError('Setup and samples must use the same IR')
        fixed = {field: int(runs[0][field]) for field in (
            'min_logical_macs', 'max_tensor_arena_bytes', 'user_cycles',
            'paging_cycles', 'reserved_cycles', 'total_cycles')}
        if any(int(r[k]) != v for r in runs for k, v in fixed.items()):
            raise ValueError('Inconsistent statements or cycle counts')
        if sum(fixed[k] for k in ('user_cycles', 'paging_cycles','reserved_cycles')) != fixed['total_cycles']:
            raise ValueError('Wrong cycle sum')
        g = float(setup['compile_and_oracle_seconds'])*1000
        p = median(float(r['prove_s'])*1000 for r in runs)
        v = median(float(r['verify_ms']) for r in runs)
        rows.append(dict(model=model, tokens=t, **fixed, prepare_ms=g, prove_ms=p, verify_ms=v,
                         once_ms=g+p, requests_below_10ms=floor((g+p)/10)+1,
                         requests_below_1ms=floor(g+p)+1))
    return rows


def amortized(row, n):
    cost, v = row['once_ms'], row['verify_ms']
    return dict(model=row['model'], tokens=row['tokens'], requests=n,
                prover_ms_per_request=cost/n, one_verification_ms_per_request=(cost+v)/n,
                verify_each_ms_per_request=cost/n+v)


def checker_pins():
    """Trust local guest builds, never an identity supplied by a benchmark file."""
    from .run import run_host
    from zktee.zkproof import _environment
    env = _environment()
    pins = {}
    for checker in ('optimized', 'ling'):
        identity = run_host(env, 'identity', ling=checker == 'ling')
        pins[checker] = identity['relation'], identity['image_id']
    return pins


def published_matrix(root):
    """Pin each relation separately and require matching measurement conditions."""
    from .program import MODELS, PUBLISHED_LARGE
    from . import ling
    pins = checker_pins()
    settings = None
    for folder, models in [('optimized', MODELS), ('published', PUBLISHED_LARGE), ('ling', ling.MODELS)]:
        meta = json.loads((root/folder/'environment.json').read_text())
        checker = 'ling' if folder == 'ling' else 'optimized'
        if (meta['checker'] != checker or (meta['relation'], meta['image_id']) != pins[checker]
                or (checker == 'ling' and meta['revision'] != ling.REVISION)):
            raise ValueError('Wrong checker or source for experiment')
        current = {k: meta[k] for k in ('backend', 'cpu', 'threads', 'r0vm',
                   'batch', 'mode', 'prefix_tokens', 'dtype', 'logits', 'repetitions')}
        if (settings is not None and current != settings) or meta['repetitions'] != 3:
            raise ValueError('Incompatible measurement conditions')
        settings = current
        data = read_csv(root/folder/'summary.csv')
        if (meta['configs'] != {name: asdict(m) for name, m in models.items()}
                or {r['model'] for r in data} != set(models)):
            raise ValueError('Expected only the published model configurations')
        for name, model in models.items():
            release = sorted((r for r in data if r['model'] == name), key=lambda r: int(r['tokens']))
            if (len({r['commitment'] for r in release}) != 1
                    or tuple(int(r['tokens']) for r in release) != model.lengths
                    or any(int(r['repetitions']) != meta['repetitions'] for r in release)):
                raise ValueError(f'Unmatched inputs for {name}')
            yield name, [dict(r, checker=checker, image_id=meta['image_id']) for r in release]


def context_budget(root):
    """Sum the measured medians for each release's exact prefill lengths."""
    for model, release in published_matrix(root):
        for selected in (release[:1], release):
            seconds = sum(float(r['prove_s_median']) for r in selected)
            yield dict(model=model, checker=release[0]['checker'], certificates=len(selected),
                       tokens=' '.join(r['tokens'] for r in selected), total_prove_s=seconds,
                       avg_ms_at_100=10*seconds, avg_ms_at_1000=seconds,
                       avg_ms_at_10000=seconds/10, requests_below_10ms=floor(100*seconds)+1)


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import NullLocator
    ink, gray = '#142f43', '#496276'
    plt.rcParams.update({'font.size':9, 'text.color':ink, 'axes.titlecolor':ink,
                         'axes.titleweight':'bold', 'axes.labelcolor':gray, 'pdf.fonttype':42,
                         'xtick.color':gray, 'ytick.color':gray, 'axes.edgecolor':'#d7e1e9'})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.8))
    fig.subplots_adjust(left=.12, right=.97, top=.8, bottom=.26, wspace=.37)
    for ax, title in zip((a, b), ('A   Measured segment composition', 'B   Derived average cost per request')):
        ax.set_title(title, loc='left', pad=20, fontsize=11)
        ax.tick_params(length=0, pad=5)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
    a.text(0,1.035,'Llama 3  /  share of padded cycles',transform=a.transAxes,color=gray)
    a.set_xlim(0,100)
    a.set_xticks([0,25,50,75,100], ['0%','25%','50%','75%','100%'])
    a.set_yticks(range(3), [f"{r['model'].split('-')[-1].upper()}   {r['tokens']:,}" for r in rows])
    a.set_ylim(2.6,-.6)
    for i, row in enumerate(rows):
        left = 0
        for key, label, fill in [('user_cycles','Guest work','#295779'),
                                 ('paging_cycles','Paging','#128577'),
                                 ('reserved_cycles','Reserved','#d5e0e8')]:
            share = row[key]*100/row['total_cycles']
            a.barh(i,share,left=left,height=.55,color=fill,label=label if i==0 else None)
            a.text(left+share/2,i,f'{share:.1f}',va='center',ha='center',fontsize=8,
                   color=ink if key=='reserved_cycles' else 'white')
            left += share
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.145),ncol=3,frameon=False,handlelength=1.2)
    b.text(0,1.035,'Llama 3 8B  /  128 tokens  /  one static claim',transform=b.transAxes,color=gray)
    b.set_xscale('log')
    b.set_yscale('log')
    ns = [k*10**j for j in range(4) for k in (1,2,5)] + [10000]
    for key,label,color in [('verify_each_ms_per_request','Verify each request','#b65420'),
                            ('one_verification_ms_per_request','Verify once','#007d72')]:
        b.plot(ns, [amortized(rows[0],n)[key] for n in ns], color=color, label=label, lw=2, marker='o',ms=3)
    b.set_xticks([1,10,100,1000,10000],['1','10','100','1,000','10,000'])
    b.set_yticks([.5,1,10,100,1000,4000],['0.5','1','10','100','1,000','4,000'])
    b.xaxis.set_minor_locator(NullLocator())
    b.yaxis.set_minor_locator(NullLocator())
    b.set_ylabel('Milliseconds per request')
    b.set_xlabel('Requests sharing the certificate',labelpad=7)
    b.grid(axis='both',color='#dfe6ec',lw=.65)
    b.legend(loc='upper right',frameon=False,fontsize=8.5)
    fig.text(.017,.015,'CPU only. Panel B includes preparation, proving and verification. It excludes inference, network and cache access.',fontsize=8.3,color=gray)
    for ext in ('pdf','png'):
        fig.savefig(out/f'amortization.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT)
    parser.add_argument('--cases', type=Path, help='extract the three preparation times from an existing cases.json')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--context-budget', action='store_true', help='also report the four-length sweep')
    args = parser.parse_args()
    base = args.results
    prep = extract(args.cases or base/'cases.json')
    rows = observed(read_csv(base/'samples.csv'), prep)
    write_csv(base/'preparation.csv', prep)
    write_csv(base/'breakdown.csv', rows)
    write_csv(base/'amortization.csv', [amortized(r,n) for r in rows for n in (1,10,100,1000,10000)])
    if args.plot:
        plot(rows, base)
    if args.context_budget:
        write_csv(base.parent/'published/context_budget.csv', list(context_budget(base.parent)))
        write_csv(base.parent/'published/matrix.csv', [r for _, group in published_matrix(base.parent) for r in group])
