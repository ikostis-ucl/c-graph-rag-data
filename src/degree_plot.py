"""Plot the node degree distribution of a graph of data/, as a PDF for the paper.

The degree of a node is the number of triples of triples.csv that have it as head or tail (parallel triples between
the same two nodes count once each). The plot shows, on log-log axes, how many nodes have each degree, the median
degree, and the three nodes of highest degree. The PDF has no title (the paper's caption gives it) and is sized for
the text width of an LNCS page; its fonts are embedded. The counts are printed.

    uv run src/degree_plot.py                       (cwq-test)
    uv run src/degree_plot.py cwq-eval              (the graphs named)

Output: data/figures/<graph>_degree.pdf.
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

from common import DATA

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT = ["cwq-test"]
HUBS = 3                           # nodes of highest degree named on the plot
SIZE = (4.8, 2.9)                  # inches: the 12.2 cm text width of an LNCS page
INK, MUTED, MARK, GRID, AXIS = "#0b0b0b", "#52514e", "#2a78d6", "#e4e3df", "#bdbcb6"


def degrees(name):
    """(degree of each node, node texts, number of triples) of data/<name>/."""
    nodes = pd.read_csv(DATA / name / "nodes.csv", usecols=["node", "text"])
    triples = pd.read_csv(DATA / name / "triples.csv", usecols=["head", "tail"])
    deg = np.bincount(np.concatenate([triples["head"].to_numpy(), triples["tail"].to_numpy()]), minlength=len(nodes))
    return deg, nodes["text"].to_numpy(), len(triples)


def plot(name):
    deg, text, n_triples = degrees(name)
    k, count = np.unique(deg[deg > 0], return_counts=True)
    median = float(np.median(deg))
    hubs = np.argsort(-deg)[:HUBS]
    print(f"{name}: {len(deg):,} nodes, {n_triples:,} triples, {int((deg == 0).sum())} without a triple; degree "
          f"median {median:g}, mean {deg.mean():.2f}, 90th percentile {np.percentile(deg, 90):g}, "
          f"99th {np.percentile(deg, 99):g}, max {deg.max():,}")
    for i in hubs:
        print(f"  {text[i]}: {deg[i]:,}")

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})
    fig, ax = plt.subplots(figsize=SIZE)
    ax.scatter(k, count, s=7, color=MARK, edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("degree (triples of the node)", color=MUTED)
    ax.set_ylabel("number of nodes", color=MUTED)
    ax.axvline(median, color=MUTED, lw=0.7, ls=(0, (3, 3)), zorder=2)
    ax.text(median * 1.1, count.max() * 0.5, f"median {median:g}", color=MUTED, fontsize=7)
    ax.text(0.98, 0.97, "highest degree\n" + "\n".join(f"{text[i]}: {deg[i]:,}" for i in hubs),
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=MUTED, linespacing=1.4)
    ax.grid(True, which="major", color=GRID, lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=7)
    fig.tight_layout()
    out = DATA / "figures" / f"{name}_degree.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"  -> {out}")


def main():
    for name in sys.argv[1:] or DEFAULT:
        plot(name)


if __name__ == "__main__":
    main()
