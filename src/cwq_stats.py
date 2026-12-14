"""Size of the CWQ graphs, the hubs that the gold paths pass through, and the answer distances, as reported in the
C-Graph-RAG paper (Sec. 5.1) and in the README (Size and hubs).

    uv run src/cwq_stats.py [GRAPH ...]    (default: cwq-train cwq-eval cwq-test; after cwq_build.py and
                                            cwq_evidence.py on the same graphs)

Edges and degrees are those of the C-Graph-RAG code: one edge per ordered pair (head, tail) of triples.csv, holding
every relation stated from head to tail, self loops removed. A node's degree is the number of edges at it, in either
direction, and a hub is a node with more than HUB edges (the edge limit H of the paper).

The gold paths of a question run inside its gold evidence (evidence.jsonl), taken as undirected, from a question entity
node to a gold answer node the evidence reaches, by a shortest path in the evidence. The nodes a gold path passes
through are its nodes other than the answer it ends at: the question entity node and the intermediate nodes, where a
retriever that grows paths from the question entities has to choose an edge. Percentages are of the questions with a
gold path.

The answer distance is the `facts` field of questions.jsonl (cwq_build.py): an unnamed node does not count as a hop,
as in the beam search, whose steps cross unnamed nodes in one round. The share of questions within L = 4 facts sets
the hop limit L on cwq-eval.
"""
import json
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from common import DATA

DEFAULT = ["cwq-train", "cwq-eval", "cwq-test"]
HUB = 200
LARGER = [1_000, 10_000]
L = 4


def degrees(name):
    """The degree of every node, and the counts of nodes, triples and edges."""
    n = len(pd.read_csv(DATA / name / "nodes.csv", usecols=["node"]))
    t = pd.read_csv(DATA / name / "triples.csv", usecols=["head", "tail"]).to_numpy()
    pairs = np.unique(t[t[:, 0] != t[:, 1]], axis=0)
    deg = np.bincount(pairs[:, 0], minlength=n) + np.bincount(pairs[:, 1], minlength=n)
    return deg, n, len(t), len(pairs)


def distances(adj, s):
    """Hop distances from s in an undirected adjacency."""
    dist, todo = {s: 0}, deque([s])
    while todo:
        u = todo.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                todo.append(v)
    return dist


def passed(evidence, q_nodes):
    """The nodes that the gold paths of a question pass through (empty if it has no gold path)."""
    adj = defaultdict(set)
    for h, _, t in evidence["triples"]:
        if h != t:
            adj[h].add(t)
            adj[t].add(h)
    through = set()
    for s in q_nodes:
        if s not in adj:
            continue
        ds = distances(adj, s)
        for a in set(evidence["answers_reached"]) & ds.keys() - {s}:
            da = distances(adj, a)
            through |= {v for v in ds if v in da and ds[v] + da[v] == ds[a] and v != a}
    return through


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def report(name):
    deg, n, triples, edges = degrees(name)
    with open(DATA / name / "questions.jsonl") as f:
        questions = {q["id"]: q for q in map(json.loads, f)}
    facts = np.array([q["facts"] for q in questions.values()])
    print(f"{name}: {len(questions)} questions, {n:,} nodes, {edges:,} edges, {triples:,} triples")
    print(f"  degree mean {deg.mean():.1f}, median {np.median(deg):.0f}, 99th percentile {pct(deg, 99):.0f}, "
          f"max {deg.max():,}; nodes with > {HUB} edges {int((deg > HUB).sum()):,} ({100 * (deg > HUB).mean():.2f}%), "
          + ", ".join(f"> {h:,} edges {int((deg > h).sum())}" for h in LARGER))
    print(f"  answer distance within L = {L} facts: {100 * (facts <= L).mean():.1f}% "
          f"({int((facts <= L).sum())} of {len(facts)})")

    with open(DATA / name / "evidence.jsonl") as f:
        evidence = [json.loads(line) for line in f]
    status = pd.Series([e["status"] for e in evidence]).value_counts().to_dict()
    rows, through_deg = [], []
    for e in evidence:
        q_nodes = set(questions[e["id"]]["q_nodes"])
        through = passed(e, q_nodes)
        if not through:
            continue
        d = {v: int(deg[v]) for v in through}
        through_deg += d.values()
        rows.append(dict(hubs=sum(x > HUB for x in d.values()),
                         at_entity=any(d[v] > HUB for v in through & q_nodes),
                         at_intermediate=any(d[v] > HUB for v in through - q_nodes),
                         largest=max(d.values()),
                         **{f"over{h}": any(x > h for x in d.values()) for h in LARGER}))
    r = pd.DataFrame(rows)
    hubs = [x for x in through_deg if x > HUB]
    hit = r["hubs"] > 0
    print(f"  evidence {status}; {len(r)} of {len(questions)} questions with a gold path")
    print(f"  gold path through a hub {100 * hit.mean():.1f}% (at a question entity node "
          f"{100 * r['at_entity'].mean():.1f}%, at an intermediate node {100 * r['at_intermediate'].mean():.1f}%); "
          f"hubs passed, mean over the questions that pass one, {r.loc[hit, 'hubs'].mean():.2f}")
    print("  gold path through a node with " + ", ".join(
        f"> {h:,} edges {100 * r[f'over{h}'].mean():.1f}%" for h in LARGER))
    print(f"  degree of the passed nodes: median {pct(through_deg, 50):.0f}, 90th percentile "
          f"{pct(through_deg, 90):.0f}, max {max(through_deg):,}; of the passed hubs: median {pct(hubs, 50):.0f}, "
          f"90th percentile {pct(hubs, 90):.0f}; largest degree passed per question: median "
          f"{r['largest'].median():.0f}, 90th percentile {pct(r['largest'], 90):.0f}")


def main():
    names = sys.argv[1:] or DEFAULT
    unknown = set(names) - set(DEFAULT)
    if unknown:
        sys.exit(f"unknown graphs: {sorted(unknown)}")
    for name in names:
        report(name)


if __name__ == "__main__":
    main()
