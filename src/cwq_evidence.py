"""Gold evidence of the CWQ questions: the triples of a graph that match the question's SPARQL query. The paper
uses it to select the questions of Sec. 4 (cwq_node_build.py, cwq_edge_build.py) and for the gold paths of
cwq_stats.py; complete-chain hit is scored on it in c-graph-rag-eval.

    uv run src/cwq_evidence.py [GRAPH ...]    (default: cwq-eval cwq-test; cwq-train for cwq_stats.py)

The triple patterns of the WHERE clause (original release) are matched on the triples of a graph, with ?x, the
answer variable, bound to the answer nodes of the question. Variables bind to any node. A constant (ns:m.*,
ns:g.*) binds to one node for the whole question: the node whose text is its Freebase id if the graph has one
(an unnamed node), otherwise a named question entity (q_nodes), since the RoG release gives the constants of the
query by name, as the question entities. Distinct constants bind to distinct nodes. FILTER (?a != ?b) and FILTER (?a != constant) are applied. Other filters
(dates, EXISTS), ORDER BY and LIMIT are ignored and listed in `ignored`; a question with UNION or nested groups is
`unsupported`, with no patterns.

The RoG subgraphs often keep a fact in one direction only, (b, r', a) for the (a, r, b) of the query, where r' is
the reverse relation of r in Freebase. Two relations are taken as reverses when each is the other's most frequent
partner in opposite triples (b, r', a) of (a, r, b), counted over the cwq-eval and cwq-test graphs, with at least
MIN_REVERSE such pairs. A pattern matches a triple in either form; the evidence holds the triple as stored.

When the named constants can be bound to the question entities in more than one way, the binding whose matches
reach the most answers is chosen. The evidence is the union of the triples of the chosen matches.

When no match exists, the patterns are dropped fewest first, and the first subset with a match (in the order of
itertools.combinations over the patterns) is used: the question is `partial` and `missing` holds the dropped patterns. The patterns left must join ?x to a constant,
so the evidence stays anchored to the question; when no such subset matches, the question is `unmatched`.

Each question is matched on the merged graph of its split (data/<name>/triples.csv) and, for cwq-eval and cwq-test,
on its own RoG subgraph; the evidence is that of the merged graph, the subgraph only gives `status_subgraph` (null on
cwq-train, whose RoG split is too large to load whole).

Output: data/<name>/evidence.jsonl, one question per line:
  id, status (complete, partial, unmatched, unsupported), patterns (the parsed triple patterns), missing,
  ignored, constants (Freebase id -> node), answers_reached (node ids), triples ([head, relation, tail] node ids),
  truncated (the search stopped at MAX_MATCHES matches), status_subgraph.
"""
import itertools
import json
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

from common import DATA, load_cwq, load_cwq_original
from cwq_build import normalize

SPLITS = {"cwq-eval": ("validation", "dev"), "cwq-test": ("test", "test"), "cwq-train": ("train", "train")}
DEFAULT = ["cwq-eval", "cwq-test"]
TOKEN = re.compile(r'"[^"]*"(?:@[\w-]+|\^\^[\w:]+)?|\?\w+|ns:[\w.]+|[.;{}]|UNION')
FILTER = re.compile(r"\bFILTER\s*\(", re.IGNORECASE)
STANDARD_FILTER = re.compile(r"^\(\s*!isLiteral\(\?x\)")
MIN_REVERSE = 3
MAX_MATCHES = 200_000


def strip_filters(body):
    """The body without its FILTER(...) clauses, and the filters."""
    out, filters, i = [], [], 0
    while True:
        found = FILTER.search(body, i)
        if found is None:
            out.append(body[i:])
            return "".join(out), filters
        j = found.start()
        out.append(body[i:j])
        k = body.index("(", j)
        depth = 0
        for end in range(k, len(body)):
            depth += {"(": 1, ")": -1}.get(body[end], 0)
            if depth == 0:
                break
        filters.append(re.sub(r"\s+", " ", body[k:end + 1]))
        i = end + 1


def parse(sparql):
    """Triple patterns, inequality filters, ignored features, and whether the query is supported."""
    body = sparql[sparql.index("{", sparql.index("WHERE")) + 1:sparql.rindex("}")]
    after = sparql[sparql.rindex("}") + 1:].strip()
    body = re.sub(r"#[^\n]*", "", body)
    body, filters = strip_filters(body)
    tokens = TOKEN.findall(body)
    supported = not {"{", "}", "UNION"} & set(tokens)
    patterns, current = [], []
    for tok in tokens if supported else []:
        if tok == ".":
            current = []
        elif tok == ";":
            current = current[:1]
        else:
            current.append(tok)
            if len(current) == 3:
                s, r, o = current
                patterns.append((s, r[3:] if r.startswith("ns:") else r, o))
                current = current[:1]
    unequal, ignored = [], [" ".join(after.split())] if after else []
    for f in filters:
        m = re.fullmatch(r"\(\s*(\?\w+)\s*!=\s*(\?\w+|ns:[\w.]+)\s*\)", f)
        if m:
            unequal.append(m.groups())
        elif not STANDARD_FILTER.match(f):
            ignored.append("FILTER " + f)
    return patterns, unequal, ignored, supported


def reverse_relations():
    """relation -> its reverse relation, from opposite triples in the cwq-eval and cwq-test graphs."""
    t = pd.concat([pd.read_csv(DATA / name / "triples.csv").assign(graph=name) for name in ("cwq-eval", "cwq-test")])
    both = t.merge(t, left_on=["graph", "head", "tail"], right_on=["graph", "tail", "head"], suffixes=("", "_rev"))
    counts = both.groupby(["relation", "relation_rev"]).size().rename("n").reset_index()
    best = counts.sort_values(["n", "relation_rev"], ascending=[False, True]).drop_duplicates("relation")
    best = best.set_index("relation")
    return {r: x.relation_rev for r, x in best.iterrows()
            if x.n >= MIN_REVERSE and best.relation_rev.get(x.relation_rev) == r}


class Graph:
    """Triples indexed both ways; a triple also stands for its reverse form, mapped to the stored triple."""

    def __init__(self, triples, unnamed, reverse):
        self.out, self.into, self.by_relation = defaultdict(set), defaultdict(set), defaultdict(set)
        self.stored = {}
        triples = list(triples)
        for h, r, t in triples:
            self.stored[h, r, t] = (h, r, t)
        for h, r, t in triples:
            if r in reverse:
                self.stored.setdefault((t, reverse[r], h), (h, r, t))
        for h, r, t in self.stored:
            self.out[h, r].add(t)
            self.into[r, t].add(h)
            self.by_relation[r].add((h, t))
        self.unnamed = unnamed


def is_constant(term):
    return term.startswith("ns:") or term.startswith('"')


def anchored(patterns):
    """Whether the patterns join ?x to a constant."""
    reach, grew = {"?x"}, True
    while grew:
        grew = False
        for s, _, o in patterns:
            if (s in reach) != (o in reach):
                reach |= {s, o}
                grew = True
    return any(is_constant(x) for x in reach)


def matches(g, patterns, unequal, answers, q_nodes, unnamed_id, text_of):
    """Bindings of the patterns' terms with ?x among the answers (at most MAX_MATCHES); constants bind like
    variables, to the unnamed node of their id, else to a named question entity."""
    named_q = {v for v in q_nodes if not g.unnamed[v]}
    fixed = {}
    constants = sorted({x for p in patterns for x in (p[0], p[2]) if is_constant(x)})
    for c in constants:
        if c.startswith('"'):
            fixed[c] = {v for v, s in text_of.items() if s == normalize(c.split('"')[1])}
        elif c[3:] in unnamed_id:
            fixed[c] = {unnamed_id[c[3:]]}
        else:
            fixed[c] = named_q
    found = []

    def consistent(b):
        bound = [b[c] for c in constants if c in b]
        return len(set(bound)) == len(bound) and \
            all(b[a] != b[c] for a, c in unequal if a in b and c in b) and \
            all(b[a] != unnamed_id.get(c[3:]) for a, c in unequal if a in b and c not in b and is_constant(c))

    def search(b, left):
        if len(found) >= MAX_MATCHES:
            return
        if not left:
            found.append(dict(b))
            return
        p = max(left, key=lambda p: (p[0] in b) + (p[2] in b))   # stay near what is bound
        rest = [x for x in left if x is not p]
        s, r, o = p
        if s in b and o in b:
            if b[o] in g.out[b[s], r]:
                search(b, rest)
            return
        if s in b:
            pairs = [(b[s], t) for t in g.out[b[s], r]]
        elif o in b:
            pairs = [(h, b[o]) for h in g.into[r, b[o]]]
        else:
            pairs = g.by_relation[r]
        for h, t in pairs:
            if s == o and h != t:
                continue
            if (s in b or s not in fixed or h in fixed[s]) and (o in b or o not in fixed or t in fixed[o]):
                new = {x: v for x, v in ((s, h), (o, t)) if x not in b}
                b.update(new)
                if consistent(b):
                    search(b, rest)
                for x in new:
                    del b[x]

    for a in answers:
        search({"?x": a}, list(patterns))
    return found


def choose(found, patterns):
    """The matches of the binding of the constants that reaches the most answers, and that binding."""
    constants = sorted({x for p in patterns for x in (p[0], p[2]) if is_constant(x)})
    groups = defaultdict(list)
    for b in found:
        groups[tuple(b[c] for c in constants)].append(b)
    best = max(groups, key=lambda k: (len({b["?x"] for b in groups[k]}), [-v for v in k]))
    return groups[best], dict(zip(constants, best))


def evidence(g, patterns, unequal, answers, q_nodes, unnamed_id, text_of):
    """status, missing patterns, constants, answers reached and triples of one question on one graph."""
    for k in range(len(patterns)):
        for drop in itertools.combinations(range(len(patterns)), k):
            kept = [p for i, p in enumerate(patterns) if i not in drop]
            if not anchored(kept):
                continue
            unequal_kept = [(a, c) for a, c in unequal if any(a in (p[0], p[2]) for p in kept)]
            found = matches(g, kept, unequal_kept, answers, q_nodes, unnamed_id, text_of)
            if found:
                chosen, constants = choose(found, kept)
                triples = sorted({g.stored[b.get(s, s), r, b.get(o, o)] for b in chosen for s, r, o in kept})
                return dict(status="partial" if drop else "complete",
                            missing=[" ".join(patterns[i]) for i in drop], constants=constants,
                            answers_reached=sorted({b["?x"] for b in chosen}), triples=[list(t) for t in triples],
                            truncated=len(found) >= MAX_MATCHES)
    return dict(status="unmatched", missing=[" ".join(p) for p in patterns], constants={}, answers_reached=[],
                triples=[], truncated=False)


def main(names):
    reverse = reverse_relations()
    print(f"{len(reverse) // 2} pairs of reverse relations, {sum(r == x for r, x in reverse.items())} of them "
          f"self-reverse")
    for name in names:
        rog_split, original_split = SPLITS[name]
        out = DATA / name
        nodes = pd.read_csv(out / "nodes.csv", keep_default_na=False)
        text_of = dict(zip(nodes["node"], nodes["text"].map(normalize)))
        node_of = {s: v for v, s in text_of.items()}
        unnamed = dict(zip(nodes["node"], nodes["unnamed"]))
        unnamed_id = {text_of[v]: v for v, u in unnamed.items() if u}
        merged = Graph(pd.read_csv(out / "triples.csv").itertuples(index=False, name=None), unnamed, reverse)
        questions = [json.loads(line) for line in open(out / "questions.jsonl")]
        sparql = load_cwq_original(original_split).set_index("ID")["sparql"]
        rog = None if name == "cwq-train" else load_cwq(rog_split).set_index("id")["graph"]

        status, sub_status, truncated = Counter(), Counter(), 0
        with open(out / "evidence.jsonl", "w") as f:
            for q in questions:
                patterns, unequal, ignored, supported = parse(sparql[q["id"]])
                if supported:
                    args = patterns, unequal, q["a_nodes"], q["q_nodes"], unnamed_id, text_of
                    e = evidence(merged, *args)
                    sub = None
                    if rog is not None:
                        own = Graph(((node_of[normalize(h)], r, node_of[normalize(t)]) for h, r, t in rog[q["id"]]
                                     if normalize(h) != normalize(t)), unnamed, reverse)
                        sub = evidence(own, *args)["status"]
                else:
                    e = dict(status="unsupported", missing=[], constants={}, answers_reached=[], triples=[],
                             truncated=False)
                    sub = None if rog is None else "unsupported"
                status[e["status"]] += 1
                sub_status[sub] += 1
                truncated += e["truncated"]
                f.write(json.dumps(dict(id=q["id"], status=e["status"], patterns=[" ".join(p) for p in patterns],
                                        missing=e["missing"], ignored=ignored, constants=e["constants"],
                                        answers_reached=e["answers_reached"], triples=e["triples"],
                                        truncated=e["truncated"], status_subgraph=sub)) + "\n")
                if len(questions) <= 100:
                    print(f"  {e['status']:<11} subgraph {sub:<11} answers {len(e['answers_reached'])}/"
                          f"{len(q['a_nodes'])} triples {len(e['triples']):3d} | {q['question'][:70]}")
        print(f"{name}: merged graph {dict(status)}, own subgraphs {dict(sub_status)}, "
              f"{truncated} truncated at {MAX_MATCHES} matches -> {out / 'evidence.jsonl'}")


if __name__ == "__main__":
    names = sys.argv[1:] or DEFAULT
    unknown = set(names) - set(SPLITS)
    if unknown:
        sys.exit(f"unknown graphs: {sorted(unknown)}")
    main(names)
