"""Build the CWQ graphs cwq-eval (RoG validation split), cwq-test (RoG test split) and cwq-train (RoG train split, to
train the methods that learn): the dataset of Sec. 5.1 of the C-Graph-RAG paper.

    uv run src/cwq_build.py [GRAPH ...]    (default: every graph)

Node strings are normalized (surrounding whitespace stripped, lowercased) before anything else, so
"A Room with a View" and "A room with a view" are one node. A node keeps as its text the most frequent
original spelling.

An answer that is also a question entity is removed (its string and its node): naming it in the question
gives it away, and retrieving the question entity would count as finding it. The filter below is applied
after this removal.

A question is kept if, on its own RoG subgraph:
  - it is a composition or conjunction question (comparatives and superlatives need numeric or date
    values, which the RoG subgraphs do not carry);
  - all its answers are in the subgraph, and none is an unnamed node (a Freebase id, with no name for a
    generator to give or a judge to check);
  - its answers lie two or more facts from its question entities (distances below; an unnamed node does not
    count as a hop: q - unnamed - a is one fact).
The graph of a split is the union of the kept questions' subgraphs, nodes joined on their normalized
string. Unnamed nodes stay in the graph. Exact duplicate triples and self loops are removed.

Answers are deduplicated on their normalized string. The CWQ release repeats some answers, each copy with the
same Freebase id (Lithuania nine times), and distinct entities with the same name share one node. An answer
is retrieved if the node of its normalized name is selected.

cwq-train leaves out the questions that reword a cwq-eval or cwq-test question, so that a method trained on it is
not scored on questions it was trained on. The CWQ splits share them: an id is <WebQSP id>_<hash of the inner
question>, and the train split holds other wordings of the same inner question with the same answers or part of
them (on the original release, 346 of the 898 cwq-eval questions and 363 of the 940 cwq-test ones share all their
answers). A train question is left out if it has the inner question of a scored question and an answer in common
with it, or the same text.

Output, per graph, in data/<name>/:
  nodes.csv       node, text, unnamed           (node ids 0..n-1, in order of normalized text)
  triples.csv     head, relation, tail          (node ids)
  questions.jsonl one question per line: id, type, question, answers, q_nodes, a_nodes, facts
"""
import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra

from common import DATA, cwq_shards, is_unnamed, load_cwq_original

SPLITS = {"cwq-eval": ("validation", "dev"), "cwq-test": ("test", "test"), "cwq-train": ("train", "train")}


def normalize(s):
    return s.strip().lower()


def distances(row):
    """Whether all the answers of a question are in its own subgraph, and how far they lie from its question
    entities, in facts: Freebase states an n-ary fact through an unnamed node, so q - unnamed - a is one fact, and an
    edge with exactly one unnamed end weighs 0.5, every other edge 1. Edges are undirected, one per node pair. The
    distance of a question is that of its farthest (question entity, answer) pair, rounded up."""
    nodes = {}
    for h, _, t in row.graph:
        nodes.setdefault(h, len(nodes))
        nodes.setdefault(t, len(nodes))
    n = len(nodes)
    unnamed = np.array([is_unnamed(v) for v in nodes])
    pairs = np.array([sorted((nodes[h], nodes[t])) for h, _, t in row.graph], dtype=int).reshape(-1, 2)
    pairs = np.unique(pairs, axis=0)
    i, j = pairs[pairs[:, 0] != pairs[:, 1]].T
    q = [nodes[e] for e in row.q_entity if e in nodes]
    a = [nodes[e] for e in row.a_entity if e in nodes]
    out = dict(all_answers_in=len(a) == len(row.a_entity), facts=np.nan)
    if q and a:
        fact = sp.coo_matrix((np.where(unnamed[i] ^ unnamed[j], 0.5, 1.0), (i, j)), shape=(n, n)).tocsr()
        out["facts"] = np.ceil(dijkstra(fact, directed=False, indices=q)[:, a].max())
    return out


def distinct(strings):
    """The strings without repeats on their normalized form, each with its first spelling, in order."""
    first = {}
    for s in strings:
        first.setdefault(normalize(s), s)
    return list(first.values())


class Vocabulary:
    """Normalized node strings, relations and original spellings as integer ids: the train split does not fit
    in memory as strings."""

    def __init__(self):
        self.node, self.relation, self.spelling = {}, {}, {}

    def encode(self, graph, spellings):
        """A graph of normalized (head, relation, tail) strings as an int array of shape (n, 3), and the original
        spellings of its heads and tails as an int array of shape (n, 2)."""
        node = lambda x: self.node.setdefault(x, len(self.node))
        rel = lambda x: self.relation.setdefault(x, len(self.relation))
        spell = lambda x: self.spelling.setdefault(x, len(self.spelling))
        return (np.array([(node(h), rel(r), node(t)) for h, r, t in graph], dtype=np.int64).reshape(-1, 3),
                np.array([(spell(h), spell(t)) for h, _, t in spellings], dtype=np.int64).reshape(-1, 2))


def kept_questions(rog_split, original_split, vocab):
    """The questions of a split that pass the filter, with normalized node strings; their graphs and spellings are
    encoded in vocab.

    The shards are filtered one at a time; a question repeated across shards is kept at its first occurrence,
    as in load_cwq.
    """
    types = load_cwq_original(original_split).set_index("ID")["compositionality_type"]
    kept, seen, removed = [], set(), 0
    for f in cwq_shards(rog_split):
        cwq = pd.read_parquet(f, columns=["id", "question", "answer", "q_entity", "a_entity", "graph"])
        cwq = cwq[~cwq["id"].isin(seen)].drop_duplicates("id").reset_index(drop=True)
        seen |= set(cwq["id"])
        cwq["type"] = cwq["id"].map(types)
        cwq["q_entity"] = cwq["q_entity"].map(lambda q: list(dict.fromkeys(map(normalize, q))))
        cwq["a_entity"] = cwq["a_entity"].map(lambda a: list(dict.fromkeys(map(normalize, a))))
        given = cwq["q_entity"].map(set)
        removed += sum(len([a for a in A if a in g]) for A, g in zip(cwq["a_entity"], given))
        cwq["a_entity"] = [[a for a in A if a not in g] for A, g in zip(cwq["a_entity"], given)]
        cwq["answer"] = [[s for s in A if normalize(s) not in g] for A, g in zip(cwq["answer"], given)]
        # the type test first, so that the graphs of the questions it drops are never normalized
        cwq = cwq[cwq["type"].isin(["composition", "conjunction"])].reset_index(drop=True)
        spellings = cwq["graph"]  # original strings, used only to pick each node's text
        cwq["graph"] = cwq["graph"].map(lambda g: [(normalize(h), r, normalize(t)) for h, r, t in g])
        d = pd.DataFrame([distances(row) for row in cwq.itertuples()])
        unnamed_answer = cwq["a_entity"].map(lambda a: any(map(is_unnamed, a)))
        keep = d["all_answers_in"] & ~unnamed_answer & (d["facts"] >= 2) & np.isfinite(d["facts"])
        out = cwq[keep].assign(facts=d.loc[keep, "facts"].astype(int))
        out["graph"], out["spellings"] = zip(*map(vocab.encode, out["graph"], spellings[keep])) if len(out) else ([], [])
        kept.append(out)
        del cwq, d, spellings
    print(f"{rog_split}: {removed} answers that are question entities removed")
    return pd.concat(kept, ignore_index=True)


def inner_question(qid):
    """The hash of the inner question, the part of a CWQ id after "_"."""
    return qid.partition("_")[2]


def drop_rewordings(train, scored):
    """train without the questions that reword one of scored: the same inner question with an answer in common
    (normalized; a rewording can keep only part of the answers, e.g. "last won" for "won"), or the same normalized
    text."""
    answers_of = defaultdict(list)
    for q in scored.itertuples():
        answers_of[inner_question(q.id)].append({normalize(a) for a in q.answer})
    texts = set(scored["question"].map(normalize))
    reworded = np.array([normalize(q.question) in texts
                         or any(A & {normalize(a) for a in q.answer} for A in answers_of[inner_question(q.id)])
                         for q in train.itertuples()], dtype=bool)
    print(f"cwq-train: {reworded.sum()} questions that reword a cwq-eval or cwq-test question left out")
    return train[~reworded].reset_index(drop=True)


def most_common_spelling(nodes, spellings):
    """For each node id met in nodes (paired with spellings, both in the order met): (node ids, the spelling met
    most often (the first met among equals) and the number of its spellings."""
    pairs = pd.DataFrame({"node": nodes, "spelling": spellings, "first": np.arange(len(nodes))})
    c = pairs.groupby(["node", "spelling"], sort=False).agg(count=("first", "size"), first=("first", "min"))
    c = c.reset_index().sort_values(["node", "count", "first"], ascending=[True, False, True])
    best = c.drop_duplicates("node")
    return best["node"].to_numpy(), best["spelling"].to_numpy(), c.groupby("node").size().loc[best["node"]].to_numpy()


def write(name, kept, vocab):
    strings = np.array(list(vocab.node), dtype=object)
    relations = np.array(list(vocab.relation), dtype=object)
    spelled = np.array(list(vocab.spelling), dtype=object)
    g = np.unique(np.concatenate(list(kept["graph"])), axis=0)
    g = g[g[:, 0] != g[:, 2]]
    used = np.unique(g[:, [0, 2]])
    keys = sorted(strings[used])
    node = {s: i for i, s in enumerate(keys)}
    new_id = np.full(len(strings), -1, dtype=np.int64)
    new_id[used] = [node[s] for s in strings[used]]
    # spellings of every head and tail of the questions (self loops too), in order: head, tail, next triple
    met, spelling, n_spellings = most_common_spelling(
        np.concatenate([x[:, [0, 2]].ravel() for x in kept["graph"]]),
        np.concatenate([x.ravel() for x in kept["spellings"]]))
    text_of = dict(zip(met, spelled[spelling]))
    texts = [text_of[vocab.node[s]] for s in keys]

    out = DATA / name
    out.mkdir(exist_ok=True)
    pd.DataFrame({"node": range(len(keys)), "text": texts, "unnamed": [is_unnamed(s) for s in keys]}) \
        .to_csv(out / "nodes.csv", index=False)
    rank = np.empty(len(relations), dtype=np.int64)
    rank[np.argsort(relations, kind="stable")] = np.arange(len(relations))
    h, r, tl = new_id[g[:, 0]], g[:, 1], new_id[g[:, 2]]
    order = np.lexsort((tl, rank[r], h))   # as sorted((head, relation, tail)) with the relation compared as a string
    t = pd.DataFrame({"head": h[order], "relation": relations[r[order]], "tail": tl[order]})
    t.to_csv(out / "triples.csv", index=False)
    with open(out / "questions.jsonl", "w") as f:
        for row in kept.itertuples():
            f.write(json.dumps(dict(
                id=row.id, type=row.type, question=row.question, answers=distinct(row.answer),
                q_nodes=[node[e] for e in row.q_entity if e in node],
                a_nodes=[node[e] for e in row.a_entity],
                facts=row.facts)) + "\n")

    n = len(keys)
    components, _ = connected_components(
        sp.coo_matrix((np.ones(len(t)), (t["head"], t["tail"])), shape=(n, n)), directed=False)
    merged = int((n_spellings - 1).sum())
    missing_q = sum(any(e not in node for e in q) for q in kept["q_entity"])
    print(f"{name}: {len(kept)} questions {kept['type'].value_counts().to_dict()}, "
          f"facts {kept['facts'].value_counts().sort_index().to_dict()}")
    print(f"  {n} nodes ({np.mean([is_unnamed(s) for s in keys]):.3f} unnamed, {merged} spellings merged "
          f"by normalization), {len(t)} triples, {t['relation'].nunique()} relations, {components} component(s); "
          f"{missing_q} questions with a question entity outside the graph")


def main():
    names = sys.argv[1:] or [*SPLITS]
    unknown = set(names) - {*SPLITS}
    if unknown:
        sys.exit(f"unknown graphs: {sorted(unknown)}")
    for name, (rog_split, original_split) in SPLITS.items():
        if name not in names:
            continue
        vocab = Vocabulary()
        kept = kept_questions(rog_split, original_split, vocab)
        if name == "cwq-train":
            scored = pd.concat([kept_questions(*SPLITS[s], Vocabulary()) for s in ("cwq-eval", "cwq-test")])
            kept = drop_rewordings(kept, scored)
            del scored
        write(name, kept, vocab)


if __name__ == "__main__":
    main()
