"""Build the CWQ graphs with node types: cwq-eval-node, cwq-test-node and cwq-train-node, from cwq-eval, cwq-test and
cwq-train (cwq_build.py), for the constraint on the type of the requested entity (Sec. 4.1 of the C-Graph-RAG paper).

    uv run src/cwq_node_build.py [GRAPH ...]    (default: every graph; after cwq_build.py, and cwq_evidence.py for
                                                 the evidence of cwq-eval-node and cwq-test-node)

Freebase gives the type of an entity as an ordinary node ("Country", "Film") joined to the entity by a
common.topic.notable_types triple. Here the types become data of the nodes: these triples are removed from the graph
and written to node_types.csv, one row per node and type, the type named by the text of its node. The nodes stay,
with their ids (a type node is often an entity too, e.g. "Author" as a profession), so node ids, q_nodes, a_nodes and
the evidence triples are those of the source graph.

RoG lists the type of a SPARQL filter (?y ns:common.topic.notable_types ns:m.01mp) among the question entities. A
question entity that is a type node is removed from q_nodes when the question's SPARQL query (original release) has
such a filter; on cwq-eval, cwq-test and cwq-train no question has more of these entities than filters, and none is
left without a question entity. A type node named in a question without a filter ("Super Bowl") stays.

The requested type of a question, `answer_type`, is read from its text only: a question that starts with "what" or
"which" (after a preposition), followed by a phrase of TYPE_PHRASES, directly, after "kind of" (or "type", "form"),
or after "is the" (or "are", "was", "were", and an optional "main", "official", "primary", "national", "current";
not for "state", as in "what is the state flower"). TYPE_PHRASES holds the most frequent requested types of
cwq-train: on its questions that match, 95% of those whose answers have a type have the matched type among them
(1,408 of 1,483; 119 more have answers without a type).

cwq-eval-node and cwq-test-node keep the questions with a requested type whose gold answers all have that type, on
the whole graph. The experiment assumes that the user asks for the right type and that the graph gives it to every
answer; a question whose answers lack the type, or have another one, tests neither the retrieval nor the constraint.
The gold answers only select the questions; `answer_type` is read from the text. cwq-train-node keeps
every question, `answer_type` null where none is requested, for the methods that train.

Output, per graph, in data/<name>/:
  nodes.csv       copied from the source graph
  triples.csv     the source triples without the common.topic.notable_types ones
  node_types.csv  node, type                    (node id, text of the type node)
  questions.jsonl the source fields, q_nodes without the type filters, and answer_type (a type of node_types.csv)
  evidence.jsonl  the source rows of the kept questions, without the common.topic.notable_types triples (eval, test)
"""
import json
import re
import shutil
import sys
from collections import Counter

import pandas as pd

from common import DATA, load_cwq_original

TYPE_RELATION = "common.topic.notable_types"
SOURCES = {"cwq-eval-node": ("cwq-eval", "dev"), "cwq-test-node": ("cwq-test", "test"),
           "cwq-train-node": ("cwq-train", "train")}
TYPE_PHRASES = {
    "Human Language": ["languages", "language"],
    "Currency": ["currencies", "currency"],
    "Country": ["country"],
    "City/Town/Village": ["cities", "city"],
    "Continent": ["continent"],
    "Film": ["movies", "movie", "films", "film"],
    "Form of Government": ["form of government", "type of government", "government"],
    "US State": ["state"],
    "Time Zone": ["time zones", "time zone", "timezones", "timezone"],
}
TYPE_FILTER = re.compile(rf"{re.escape(TYPE_RELATION)}\s+ns:")

_TYPE_OF = {p: t for t, ps in TYPE_PHRASES.items() for p in ps}
_PHRASE = "(" + "|".join(re.escape(p) for p in sorted(_TYPE_OF, key=len, reverse=True)) + r")\b"
_WH = r"^(?:in |on |at |of |to |from |for |by )?(?:what|which) "
_DIRECT = re.compile(_WH + _PHRASE)
_KIND = re.compile(_WH + r"(?:kinds?|types?|forms?) of " + _PHRASE)
_IS_THE = re.compile(_WH + r"(?:is|are|was|were) (?:the )?(?:main |official |primary |national |current )?" + _PHRASE)


def answer_type(question):
    """The type of TYPE_PHRASES that the question asks for, or None."""
    s = " ".join(question.lower().split())
    for rx in (_DIRECT, _KIND, _IS_THE):
        m = rx.match(s)
        if m and not (rx is _IS_THE and m.group(1) == "state"):
            return _TYPE_OF[m.group(1)]
    return None


def build(name):
    source, split = SOURCES[name]
    src, out = DATA / source, DATA / name
    nodes = pd.read_csv(src / "nodes.csv")
    triples = pd.read_csv(src / "triples.csv")
    text = nodes.set_index("node")["text"]
    typed = triples["relation"] == TYPE_RELATION
    node_types = triples.loc[typed, ["head", "tail"]].drop_duplicates()
    node_types = pd.DataFrame({"node": node_types["head"].to_numpy(), "type": text[node_types["tail"]].to_numpy()})
    node_types = node_types.sort_values(["node", "type"]).reset_index(drop=True)
    type_nodes = set(triples.loc[typed, "tail"])
    types_of = node_types.groupby("node")["type"].apply(set).to_dict()
    missing = set(TYPE_PHRASES) - set(node_types["type"])
    if missing:
        raise ValueError(f"{name}: types of TYPE_PHRASES with no node: {sorted(missing)}")

    sparql = load_cwq_original(split).drop_duplicates("ID").set_index("ID")["sparql"]
    with open(src / "questions.jsonl") as f:
        questions = [json.loads(line) for line in f]
    kept, dropped_entities, untyped_answers = [], 0, 0
    for q in questions:
        if TYPE_FILTER.search(sparql.get(q["id"], "")):
            q_nodes = [v for v in q["q_nodes"] if v not in type_nodes]
            if not q_nodes:
                raise ValueError(f"{q['id']}: no question entity left without its type filters")
            removed = len(q["q_nodes"]) - len(q_nodes)
            q["q_nodes"] = q_nodes
        else:
            removed = 0
        q["answer_type"] = answer_type(q["question"])
        if q["answer_type"] and name != "cwq-train-node" and not all(
                q["answer_type"] in types_of.get(a, ()) for a in q["a_nodes"]):
            untyped_answers += 1
            continue
        if q["answer_type"] or name == "cwq-train-node":
            kept.append(q)
            dropped_entities += removed

    out.mkdir(exist_ok=True)
    shutil.copyfile(src / "nodes.csv", out / "nodes.csv")
    triples[~typed].to_csv(out / "triples.csv", index=False)
    node_types.to_csv(out / "node_types.csv", index=False)
    with open(out / "questions.jsonl", "w") as f:
        for q in kept:
            f.write(json.dumps(q) + "\n")
    if (src / "evidence.jsonl").exists() and name != "cwq-train-node":
        ids = {q["id"] for q in kept}
        with open(src / "evidence.jsonl") as f, open(out / "evidence.jsonl", "w") as g:
            for e in map(json.loads, f):
                if e["id"] in ids:
                    e["triples"] = [t for t in e["triples"] if t[1] != TYPE_RELATION]
                    g.write(json.dumps(e) + "\n")

    asked = Counter(q["answer_type"] for q in kept if q["answer_type"])
    print(f"{name}: {len(kept)} of {len(questions)} {source} questions, {sum(asked.values())} with a requested type; "
          f"{int(typed.sum())} type triples moved to node_types.csv ({len(node_types)} rows, "
          f"{node_types['type'].nunique()} types); {dropped_entities} type filters removed from q_nodes; "
          f"{untyped_answers} questions left out, a gold answer without the requested type")
    print("  requested types:", dict(asked.most_common()))


def main():
    for name in sys.argv[1:] or SOURCES:
        build(name)


if __name__ == "__main__":
    main()
