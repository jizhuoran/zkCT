"""Plot a verified CSV using matplotlib. No private inputs or Rust build needed."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


def plot(out, baseline=None):
    with (out / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (out / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    prior = []
    if baseline:
        with (baseline / "summary.csv").open() as f:
            prior = list(csv.DictReader(f))
        fields = ("model", "tokens", "commitment", "min_logical_macs", "max_tensor_arena_bytes")
        if len(prior) != len(rows) or any(a[k] != b[k] for a, b in zip(rows, prior) for k in fields):
            raise ValueError("baseline must use the same IR and policies in the same order")
    colors = ["#2D5DA1", "#008578", "#AF5022"]
    models = list(dict.fromkeys(r["model"] for r in rows))
    labels = ["Llama 2 7B", "Llama 3 8B", "Llama 3 70B"]
    ink = "#162C40"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "text.color": ink, "axes.labelcolor": ink,
                         "axes.titlecolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.35), gridspec_kw={"width_ratios": [1.1, 1, 1.15]})
    fig.subplots_adjust(left=.177, right=.98, bottom=.205, top=.865, wspace=.23)
    work, prover, cycles = axes
    y = [i + .65 * (i // 4) for i in range(len(rows))]
    for ax, title in zip(axes, ["A   Logical prefill MACs", "B   CPU proof generation", "C   zkVM cycles"]):
        ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=13)
        ax.set_ylim(y[-1]+.65, -.65)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#BDCAD3")
        for i in (3, 7):
            ax.axhline((y[i]+y[i+1])/2, color="#DBE2E9", linewidth=.7, zorder=-1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E5EBEF", linewidth=.65)
    work.set_xscale("log")
    work.set_xlim(.55, 1200)
    work.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    work.minorticks_off()
    work.set_xlabel("Trillion MACs (log scale)", labelpad=8)
    prover.set_xlabel("Seconds per certificate", labelpad=8)
    prover.set_xlim(0, max(float(r["prove_s_max"]) for r in rows + prior)*1.15)
    total = max(int(r["total_cycles"]) for r in rows)
    ticks = [i * total // 4 for i in range(5)]
    cycles.set_xticks(ticks, [str(t // 1024) for t in ticks])
    cycles.set_xlim(0, total)
    cycles.set_xlabel("Cycles (×1,024)", labelpad=8)
    fills = ["#345975", "#79B4B1", "#DBE3EB"]
    for i, (row, pos) in enumerate(zip(rows, y)):
        g = models.index(row["model"])
        color = colors[g]
        if i % 4 == 0:
            work.text(-.70, pos+1.5, labels[g], va="center", color=color, weight="bold",
                      transform=work.get_yaxis_transform(), fontsize=9.5)
        work.text(-.04, pos, f"{int(row['tokens']):,}", va="center", ha="right",
                  transform=work.get_yaxis_transform())
        val = float(row["logical_macs"])/1e12
        work.hlines(pos, .55, val, color=color, lw=1.5, alpha=.65)
        work.scatter(val, pos, s=28, color=color, zorder=3)
        median = float(row["prove_s_median"])
        if prior:
            old = float(prior[i]["prove_s_median"])
            prover.barh(pos, old, height=.54, color="#E4EAEE")
            prover.text(old+.13, pos, f"{old:.2f}", va="center", fontsize=8, color="#516677")
        prover.barh(pos, median, height=.54, color=color, alpha=.92)
        values = [float(s["prove_s"]) for s in samples if s["model"] == row["model"]
                  and s["tokens"] == row["tokens"]]
        prover.text(max(values)+.13, pos, f"{median:.2f}", va="center", fontsize=8)
        prover.hlines(pos, min(values), max(values), color=ink, linewidth=1.4)
        left = 0
        for key, fill in zip(("user_cycles", "paging_cycles", "reserved_cycles"), fills):
            width = int(row[key])
            cycles.barh(pos, width, left=left, height=.65, color=fill)
            left += width
    work.text(-.04, 1.04, "Tokens", transform=work.transAxes, ha="right", weight="bold")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(fills, ["Guest work", "Paging", "Reserved"])],
               ncols=3, loc="lower right", bbox_to_anchor=(.99, .015), frameon=False, handlelength=1.2,
               columnspacing=1.2, fontsize=8.5)
    note = "\nGray bars show baseline medians. Panel C shows optimized cycles." if prior else ""
    fig.text(.025, .049, f"Batch 1, BF16, full logits. Bars in B show medians, lines show min–max (n = {rows[0]['repetitions']})." + note,
             fontsize=8.5, color="#435B70")
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"matrix.{suffix}", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", type=Path, help="overlay previous proof times")
    args = parser.parse_args()
    plot(args.out, args.baseline)
