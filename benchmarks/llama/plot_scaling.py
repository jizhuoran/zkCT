"""Plot the measured published model configurations and the exact-key trace replay."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator
from .amortize import published_matrix, read_csv
from zktee.ir import require

ROOT = Path('runs')
BLUE, TEAL, ORANGE, PURPLE = '#275995', '#08776F', '#B84B19', '#7C4D94'
INK, GRAY = '#162F43', '#496276'
plt.rcParams.update({'font.size':9, 'text.color':INK, 'axes.titleweight':'bold',
                     'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'axes.titlecolor':INK,
                     'axes.labelcolor':INK, 'xtick.color':GRAY, 'ytick.color':GRAY})


def panels(titles):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.65))
    fig.subplots_adjust(left=.085, right=.985, top=.84, bottom=.26, wspace=.23)
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=11, loc='left', pad=12)
        ax.set_axisbelow(True)
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#A9BAC6')
        ax.grid(axis='y', color='#DDE6EB', linewidth=.7)
        ax.tick_params(length=0, pad=5)
    return fig, axes


def save(fig, path):
    for suffix in ('.pdf','.png'):
        fig.savefig(path.with_suffix(suffix), dpi=200, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def scaling():
    labels = {'llama-2-7b': 'Llama 2\n7B', 'llama-3-8b': 'Llama 3\n8B',
              'llama-3-70b': 'Llama 3\n70B', 'mistral-large-2407': 'Mistral\n123B',
              'llama-3.1-405b': 'Llama 3.1\n405B', 'ling-1t': 'Ling-1T\nMoE'}
    data = dict(published_matrix(ROOT))
    fig, (a, b) = panels(('A   Logical prefill work', 'B   CPU proof generation'))
    fig.set_size_inches(11.5, 3.8)
    fig.subplots_adjust(bottom=.29, wspace=.25)
    for ax in (a, b):
        ax.set_xticks(range(len(data)), [labels[name] for name in data])
        ax.set_xlim(-.5, len(data)-.5)
        ax.axvline(len(data)-1.5, lw=1.0, ls='--', color='#A6B8C6')
    a.set_yscale('log')
    a.set_ylim(.55, 6000)
    a.set_ylabel('Trillion MACs (log scale)')
    a.set_yticks([1, 10, 100, 1000, 4000], ['1', '10', '100', '1,000', '4,000'])
    a.yaxis.set_minor_locator(NullLocator())
    b.set_ylim(0, 1.15 * max(float(r['prove_s_max']) for g in data.values() for r in g))
    b.set_ylabel('Seconds per certificate')
    for i, rows in enumerate(data.values()):
        work = [int(r['logical_macs'])/1e12 for r in rows]
        a.vlines(i, min(work), max(work), color='#A6B8C6', lw=1.6)
    series = [('128', BLUE, 'o'), ('512', TEAL, 's'), ('2,048', ORANGE, '^'),
              ('4,096 (7B) / 8,192 (others)', PURPLE, 'D')]
    for j, (length, color, marker) in enumerate(series):
        points = [rows[j] for rows in data.values()]
        a.scatter(range(len(data)), [int(r['logical_macs'])/1e12 for r in points],
                  color=color, marker=marker, s=38, edgecolor='white', linewidth=.6, zorder=3, label=length)
        seconds = [float(r['prove_s_median']) for r in points]
        errors = [[v-float(r['prove_s_min']) for v, r in zip(seconds, points)],
                  [float(r['prove_s_max'])-v for v, r in zip(seconds, points)]]
        b.bar([i + (j-1.5)*.195 for i in range(len(data))], seconds, width=.17, color=color,
              yerr=errors, error_kw=dict(ecolor=INK, lw=.8, capsize=1.6, capthick=.8))
    handles, names = a.get_legend_handles_labels()
    fig.legend(handles, names, ncol=4, title='Prefill tokens   /   Medians and min–max of three runs   /   Dashed line separates dense and MoE checkers',
               loc='lower center', frameon=False, bbox_to_anchor=(.53,.005))
    save(fig, ROOT/'published/scaling')


def reuse():
    folder = ROOT/'trace'
    rows = read_csv(folder/'replay.csv')
    fig, (a,b) = panels(('A   Distinct certificates', 'B   Proof generation per request'))
    for ax in (a,b):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Requests served so far', labelpad=6)
        ax.set_xlim(1,1100)
        ax.set_xticks([1,10,100,1000],['1','10','100','1,000'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    a.set_ylim(.75,1100)
    a.set_yticks([1,4,10,31,100,300,1000],['1','4','10','31','100','300','1,000'])
    a.set_ylabel('Certificates (log scale)')
    b.margins(y=.1)
    b.set_ylabel('ms / request (log scale)')
    for key, title, color in [('fixed','Fixed at 512',BLUE), ('four','4 lengths',TEAL),
                              ('grid','31 lengths',ORANGE), ('integers','Integer lengths',PURPLE)]:
        group = [r for r in rows if r['scenario']==key]
        require(len(group)==1000, 'incomplete replay')
        x = [int(r['requests']) for r in group]
        a.step(x, [int(r['certificates']) for r in group], where='post', lw=1.6,
               color=color, label=title)
        b.plot(x, [float(r['prove_ms_per_request']) for r in group], lw=1.6,
               color=color, linestyle='--' if key=='integers' else '-')
    b.text(.97,.82,'Dashed: partly estimated',ha='right',transform=b.transAxes,fontsize=8,color=PURPLE)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',frameon=False,bbox_to_anchor=(.53,.005))
    save(fig, folder/'reuse')


if __name__ == '__main__':
    scaling()
    if (ROOT/'trace/replay.csv').is_file():
        reuse()
