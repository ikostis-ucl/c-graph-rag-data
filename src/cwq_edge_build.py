"""Build the CWQ datasets with named relations: cwq-eval-edge and cwq-test-edge, from cwq-eval and cwq-test
(cwq_build.py, cwq_evidence.py) and the relations an LLM read in each question, for the constraint on the relations
the query names (Sec. 4.2 of the C-Graph-RAG paper).

    uv run src/cwq_edge_build.py NAME ROWS    (NAME: cwq-eval-edge or cwq-test-edge; ROWS: the rows.jsonl of
                                               cgrag.experiments.relation_llm_check in c-graph-rag, one model)

The relations of a question are those the model returned (its `returned`, Freebase relation names, repeats removed),
chosen among the relations within radius 2 of its entities. A question is kept when the model returned at least one
relation and every relation it returned is correct (`all_correct` of the row): an edge carrying it joins, in either
direction, the two nodes of a triple of the question's evidence, which is complete and reaches every gold answer. The
experiment assumes that the relations the query names are read correctly; a question with a wrong relation tests
neither the retrieval nor the constraint. The relations are read from the text (and the names near the entities);
the gold evidence only selects the questions. A relation the model did not return is not named, so the gold may
hold more relations than the question names.

Output, per dataset, in data/<name>/:
  nodes.csv, triples.csv   copied from the source graph, so node ids, q_nodes, a_nodes and the evidence are its own
  questions.jsonl          the source fields of the kept questions, and relations (the names the model returned)
  evidence.jsonl           the source rows of the kept questions
"""
import json
import shutil
import sys
from collections import Counter

from common import DATA

SOURCES = {"cwq-eval-edge": "cwq-eval", "cwq-test-edge": "cwq-test"}


def build(name, rows_path):
    src, out = DATA / SOURCES[name], DATA / name
    with open(rows_path) as f:
        rows = [json.loads(line) for line in f]
    models = {r["model"] for r in rows}
    if len(models) != 1:
        raise ValueError(f"{rows_path}: rows of {len(models)} models, expected one")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"{rows_path}: a question with more than one row")
    with open(src / "questions.jsonl") as f:
        questions = [json.loads(line) for line in f]
    unknown = set(by_id) - {q["id"] for q in questions}
    if unknown:
        raise ValueError(f"{rows_path}: {len(unknown)} rows of questions not in {src.name}")

    kept, failed, empty, wrong = [], 0, 0, 0
    for q in questions:
        r = by_id.get(q["id"])
        if r is None:
            continue
        if r["returned"] is None:
            failed += 1
        elif not r["returned"]:
            empty += 1
        elif not r["all_correct"]:
            wrong += 1
        else:
            q["relations"] = list(dict.fromkeys(r["returned"]))
            kept.append(q)

    out.mkdir(exist_ok=True)
    for f in ("nodes.csv", "triples.csv"):
        shutil.copyfile(src / f, out / f)
    with open(out / "questions.jsonl", "w") as f:
        for q in kept:
            f.write(json.dumps(q) + "\n")
    ids = {q["id"] for q in kept}
    with open(src / "evidence.jsonl") as f, open(out / "evidence.jsonl", "w") as g:
        for line in f:
            if json.loads(line)["id"] in ids:
                g.write(line)

    m = Counter(len(q["relations"]) for q in kept)
    print(f"{name}: {len(kept)} of {len(questions)} {src.name} questions ({len(rows)} read by {models.pop()}); "
          f"left out: {wrong} with a wrong relation, {empty} with none, {failed} without a reply")
    print("  relations per question:", dict(sorted(m.items())))


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in SOURCES:
        sys.exit(__doc__)
    build(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
