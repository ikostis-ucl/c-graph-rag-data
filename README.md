# c-graph-rag-data

Data processing for the experiments of the C-Graph-RAG paper ([code](https://github.com/ikostis-ucl/c-graph-rag)). Turns ComplexWebQuestions (RoG release) into the common graph and question format every method reads.

No data is tracked in this repository. `data/` is created by `download.py`, and every file under it is downloaded or produced by the scripts below.

## Setup

Requirements: git, [uv](https://docs.astral.sh/uv/) (tested with 0.10.6), an internet connection and about 4 GB of free disk space (3.4 GB of raw data, 90 MB of CWQ graphs).
uv installs Python 3.12 (`.python-version`) and the packages pinned in `uv.lock`.

```bash
git clone git@github.com:ikostis-ucl/c-graph-rag-data.git
cd c-graph-rag-data
uv sync
```

All scripts run from the repository root with `uv run src/<script>.py`.

## Reproducing the CWQ graphs

1. Download the raw data into `data/raw/`:

   ```bash
   uv run src/download.py
   ```

   This fetches the RoG-cwq parquet shards from Hugging Face (`rmanluo/RoG-cwq`) and the original ComplexWebQuestions JSON files from Dropbox.
   Files already present are skipped, so an interrupted download can be resumed by running the command again.

2. Build the graphs:

   ```bash
   uv run src/cwq_build.py                     # every graph
   uv run src/cwq_build.py cwq-eval cwq-test   # only the graphs named
   ```

   This writes `data/cwq-eval/` (from the RoG validation split, the dev split of the original release), `data/cwq-test/` (from the test split) and `data/cwq-train/` (from the train split, to train the methods that learn).
   The train split needs more memory than a laptop has (we built it on a server).
   It prints, for each graph, the counts in the table below.

3. Check the output against these counts:

   | graph | questions | composition / conjunction | nodes | triples | components |
   |---|---|---|---|---|---|
   | cwq-eval | 898 | 758 / 140 | 256,846 | 791,695 | 1 |
   | cwq-test | 940 | 812 / 128 | 241,540 | 733,464 | 1 |

### How the graphs are built

The full description is in the docstring of `src/cwq_build.py`. In short:

- Node strings are normalized (surrounding whitespace stripped, lowercased), so spellings that differ only in case become one node. A node keeps its most frequent original spelling as its text.
- An answer that is also a question entity is removed (its string and its node), since the question names it; this changes the gold of 21 cwq-eval and 17 cwq-test questions and drops none.
- A question is kept if, on its own RoG subgraph, it is a composition or conjunction question, all its answers are in the subgraph and none is an unnamed node, and its answers lie two or more facts from its question entities (an unnamed node does not count as a hop: question entity, unnamed node, answer is one fact).
- The graph of a split is the union of the kept questions' subgraphs. Unnamed nodes (Freebase ids such as `m.0abc`) stay in the graph. Duplicate triples and self loops are removed.
- Answers are deduplicated on their normalized string: the CWQ release repeats some answers, each copy with the same Freebase id. An answer is retrieved if the node of its normalized name is selected, so distinct entities with the same name count as one answer.

### Output format

Each graph directory holds three files.

| file | one row per | columns |
|---|---|---|
| `nodes.csv` | node | `node` (id, 0 to n-1), `text`, `unnamed` (True for a Freebase id without a name) |
| `triples.csv` | triple | `head`, `relation` (Freebase relation name), `tail` (node ids) |
| `questions.jsonl` | question | `id` (CWQ id), `type`, `question`, `answers` (distinct answer strings), `q_nodes`, `a_nodes` (node ids of the question entities and answers), `facts` (answer distance in facts) |

The graphs are general: each method adapts them to its own input.

### Gold evidence (optional)

```bash
uv run src/cwq_evidence.py cwq-eval cwq-test
uv run src/cwq_evidence.py cwq-train            # only for the statistics of Size and hubs
```

This writes `data/<name>/evidence.jsonl`: for each question, the triples of the graph that match its SPARQL query (original release), with `?x` bound to the answers.
A constant of the query binds to the unnamed node of its Freebase id, or else to a question entity, since the RoG release names the constants instead of giving their ids; distinct constants bind to distinct nodes.
A pattern also matches the reverse triple, `(b, r', a)` for `(a, r, b)`, where `r'` is the reverse relation of `r`: the two relations that are each other's most frequent partner in opposite triples of the CWQ graphs.
When no match exists, patterns are dropped, fewest first, as long as the rest joins the answer to a constant: the question is then `partial`, with the dropped patterns in `missing`.
The full description is in the docstring of `src/cwq_evidence.py`.

| graph | complete | partial | unmatched | unsupported (UNION) |
|---|---|---|---|---|
| cwq-eval | 815 | 77 | 6 | 0 |
| cwq-test | 812 | 110 | 14 | 4 |

| field | content |
|---|---|
| `id` | CWQ id |
| `status` | `complete`, `partial`, `unmatched` or `unsupported` |
| `patterns`, `missing` | the triple patterns of the query, and those dropped |
| `ignored` | filters other than `!=` (dates, `EXISTS`), `ORDER BY` and `LIMIT`, which are not applied |
| `constants` | Freebase id of each constant -> node id |
| `answers_reached` | the answer nodes the evidence reaches |
| `triples` | `[head, relation, tail]` node ids, as stored in `triples.csv` |
| `status_subgraph` | the status of the same matching on the question's own RoG subgraph (null on cwq-train, matched on the merged graph only) |

### Graphs with node types (optional)

```bash
uv run src/cwq_node_build.py                  # cwq-eval-node, cwq-test-node, cwq-train-node
```

This writes `data/cwq-eval-node/`, `data/cwq-test-node/` and `data/cwq-train-node/` from cwq-eval, cwq-test and cwq-train, for the constraint on the type of the requested entity.
It needs `cwq_build.py` first, and `cwq_evidence.py` for the evidence of the eval and test graphs.
The full description is in the docstring of `src/cwq_node_build.py`. In short:

- The `common.topic.notable_types` triples are removed from `triples.csv` and written to `node_types.csv`, one row per node and type, the type named by the text of its type node. The nodes stay, with their ids, so `q_nodes`, `a_nodes` and the evidence are those of the source graph.
- A question entity that is a type node is removed from `q_nodes` when the question's SPARQL query has a `notable_types` filter.
- `answer_type`, the type the question asks for, is read from the question's text alone ("what languages", "which kind of currency", "what is the main city"), with a phrase table for the 9 most frequent requested types of cwq-train.
- cwq-eval-node and cwq-test-node keep the questions with a requested type whose gold answers all have that type: the experiment assumes that the user asks for the right type and that the graph gives it to every answer. The gold answers only select the questions. cwq-train-node keeps every question, `answer_type` null where none is requested.

| graph | questions | type triples moved | type filters removed from `q_nodes` |
|---|---|---|---|
| cwq-eval-node | 183 of 898 | 36,315 (463 types) | 11 |
| cwq-test-node | 138 of 940 | 34,704 (448 types) | 6 |
| cwq-train-node | 6,092 (1,602 with a type) | 120,186 (694 types) | 275 |

| requested type | cwq-eval-node | cwq-test-node |
|---|---|---|
| Human Language | 47 | 54 |
| Continent | 32 | 6 |
| Currency | 27 | 17 |
| Form of Government | 18 | 2 |
| Country | 18 | 11 |
| Film | 14 | 16 |
| Time Zone | 13 | 25 |
| City/Town/Village | 10 | 7 |
| US State | 4 | 0 |

Left out, a gold answer without the requested type (no type, or another one): 71 questions with a requested type on cwq-eval, 101 on cwq-test. About 2.5% of the typed nodes have more than one type; an answer counts as typed when the requested type is among its types (6 answers on cwq-eval-node, 5 on cwq-test-node).

### Graphs with named relations (optional)

```bash
uv run src/cwq_edge_build.py cwq-eval-edge ROWS   # ROWS: rows.jsonl of cgrag.experiments.relation_llm_check
uv run src/cwq_edge_build.py cwq-test-edge ROWS
```

This writes `data/cwq-eval-edge/` and `data/cwq-test-edge/` from cwq-eval and cwq-test, for the constraint on the relations that the query names.
It needs `cwq_build.py` and `cwq_evidence.py` first, and the relations an LLM read in each question (`cgrag.experiments.relation_llm_check` in c-graph-rag, one model: GPT-6.1 Sol).
The full description is in the docstring of `src/cwq_edge_build.py`. In short:

- `relations`, the relations the question names, are the Freebase relation names the model returned, chosen among the relations within radius 2 of the question entities.
- A question is kept when the model returned at least one relation and all of them are correct: an edge carrying each joins the two nodes of a triple of the question's evidence (complete and reaching every gold answer). The experiment assumes that the relations are read correctly; the gold evidence only selects the questions.
- `nodes.csv`, `triples.csv` and the evidence are those of the source graph.

| graph | questions | left out, a wrong relation | relations per question (1 / 2 / 3 / 4 / 5 / 6) |
|---|---|---|---|
| cwq-eval-edge | 585 of 898 (811 with evidence read) | 226 | 28 / 405 / 55 / 57 / 37 / 3 |
| cwq-test-edge | 613 of 940 (812 with evidence read) | 199 | 41 / 431 / 46 / 40 / 51 / 4 |

### Degree plot (optional)

```bash
uv run src/degree_plot.py                       # cwq-test
uv run src/degree_plot.py cwq-eval              # the graphs named
```

This writes `data/figures/<graph>_degree.pdf`: on log-log axes, the number of nodes of each degree (the number of triples a node is the head or tail of), with the median degree and the three nodes of highest degree.
It has no title, is sized for the text width of an LNCS page and embeds its fonts, for the paper.
It also prints the counts:

| graph | nodes | triples | degree median / mean | 90th / 99th percentile | max |
|---|---|---|---|---|---|
| cwq-test | 241,540 | 733,464 | 2 / 6.07 | 8 / 53 | 20,019 (United States of America) |

## Layout

```
data/raw/cwq/rog/        RoG-cwq parquet shards (train, validation, test): question, entities, Freebase subgraph
data/raw/cwq/original/   original ComplexWebQuestions JSON (train, dev, test): SPARQL, compositionality type
data/                    outputs of the scripts below
src/                     scripts
```

## Scripts

| script | reads | writes / prints |
|---|---|---|
| `download.py` | Hugging Face, Dropbox | every file under `data/raw/`; files already present are skipped |
| `common.py` | | paths and loaders used by the other scripts |
| `cwq_build.py` | RoG-cwq train, validation and test, original train, dev and test | `data/cwq-train/`, `data/cwq-eval/`, `data/cwq-test/`: the merged subgraphs of the questions at two or more facts, node strings normalized (`nodes.csv`, `triples.csv`, `questions.jsonl`) |
| `cwq_evidence.py` | `data/cwq-*/`, original train, dev and test, RoG-cwq validation and test | `data/<name>/evidence.jsonl`: the triples that match each question's SPARQL query |
| `cwq_node_build.py` | `data/cwq-eval/`, `data/cwq-test/`, `data/cwq-train/`, original train, dev and test | `data/cwq-eval-node/`, `data/cwq-test-node/`, `data/cwq-train-node/`: the graphs with the type triples moved to `node_types.csv`, and the questions with `answer_type` |
| `cwq_edge_build.py` | `data/cwq-eval/`, `data/cwq-test/`, rows of `relation_llm_check` (c-graph-rag) | `data/cwq-eval-edge/`, `data/cwq-test-edge/`: the questions whose named relations the model read correctly, with `relations` |
| `cwq_stats.py` | `data/cwq-*/` with `evidence.jsonl` | prints the graph sizes, the hubs on the gold paths and the share of answer distances within L = 4 (Size and hubs) |
| `degree_plot.py` | `data/<graph>/nodes.csv`, `triples.csv` | `data/figures/<graph>_degree.pdf`: the node degree distribution; prints the degree statistics |

Only `download.py` and `cwq_build.py` are needed for the CWQ graphs.

## Dataset construction

This section details how the knowledge graphs and question sets of the experiments of the C-Graph-RAG paper are built from ComplexWebQuestions (CWQ) [1], a multi-hop question-answering benchmark grounded in Freebase and divided into training, validation, and test splits.
Since full Freebase contains tens of millions of nodes, recent Graph-RAG methods [2, 3] evaluate on the release of Luo et al. [4], which pairs each CWQ question with a small local Freebase subgraph extracted around the entities mentioned in that question.
However, evaluating each query on its own small, isolated subgraph makes retrieval artificially easy compared to searching a single large repository with unrelated facts and high-degree hub nodes.

To create a realistic retrieval setting without leaking information across splits, for each split we merge the local subgraphs that Luo et al. release for all questions of that split into a single shared knowledge graph $G = (V, E)$, unifying nodes whose labels differ only in letter case and removing duplicate triples and self-loops.
The release of Luo et al. also marks the entities named in each question, which form the query entity nodes $V_Q \subseteq V$, and all compared methods receive the same $V_Q$, as in standard Graph-RAG evaluation [2, 4].

Following our focus on relational chain reasoning, we retain the two multi-hop relational question types in CWQ, *composition* (sequential multi-hop chains) and *conjunction* (intersecting chains from multiple query entities), keeping questions whose ground-truth ("gold") answers all appear as nodes in $G$ at least two edges from $V_Q$ (excluding any answer already in $V_Q$, since the query names it).
For the test split, this yields 940 questions evaluated over a single shared test graph of 241,540 nodes and 733,464 edges.
We set the length penalty $\gamma$ on the validation split (898 questions), and train the learning-based baselines on the training split (6,092 questions, disjoint from the test split).

1. A. Talmor and J. Berant. The Web as a Knowledge-Base for Answering Complex Questions. NAACL-HLT 2018. https://doi.org/10.18653/v1/N18-1059
2. M. Li, S. Miao and P. Li. Simple Is Effective: The Roles of Graphs and Large Language Models in Knowledge-Graph-Based Retrieval-Augmented Generation. ICLR 2025.
3. V. Six, G. de Chalendar and E. Dufraisse. The Structure-Content Trade-off in Knowledge Graph Retrieval: A Diagnostic Study of Question Decomposition. KG-LLM Workshop at LREC 2026, pp. 166-175. https://doi.org/10.63317/4aamore77jty
4. L. Luo, Y.-F. Li, G. Haffari and S. Pan. Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning. ICLR 2024.

### Size and hubs

The numbers below are printed by:

```bash
uv run src/cwq_evidence.py cwq-train            # after the evidence of cwq-eval and cwq-test
uv run src/cwq_stats.py
```

An edge here is an ordered pair (head, tail) of `triples.csv` that holds every relation stated from head to tail, with self loops removed, as in the C-Graph-RAG code.
A node's degree is the number of edges at it, in either direction, and a hub is a node with more than 200 edges.

| graph | questions | nodes | edges | triples | degree mean / median / 99th percentile / max | nodes with > 200 / > 1,000 / > 10,000 edges |
|---|---|---|---|---|---|---|
| cwq-train | 6,092 | 769,643 | 2,316,339 | 2,426,705 | 6.0 / 2 / 54 / 52,744 | 1,897 (0.25%) / 242 / 11 |
| cwq-eval | 898 | 256,846 | 748,125 | 791,695 | 5.8 / 2 / 55 / 17,675 | 659 (0.26%) / 84 / 2 |
| cwq-test | 940 | 241,540 | 694,380 | 733,464 | 5.7 / 2 / 50 / 18,703 | 632 (0.26%) / 81 / 1 |

The gold paths of a question run inside its gold evidence (the triples that match its SPARQL query, see Gold evidence), taken as undirected, from a question entity node to a gold answer node the evidence reaches, by a shortest path in the evidence.
The nodes a gold path passes through are its nodes other than the answer it ends at, that is, the question entity node and the intermediate nodes, where a retriever that grows paths from the question entities has to choose an edge.
The cwq-train evidence is matched on the merged graph only (5,428 complete, 570 partial, 21 unmatched, 73 unsupported).

| | cwq-train | cwq-eval | cwq-test |
|---|---|---|---|
| questions with a gold path | 5,998 of 6,092 | 892 of 898 | 922 of 940 |
| gold path through a hub (> 200 edges) | 88.9% | 89.0% | 89.7% |
| hub at a question entity node | 15.7% | 22.5% | 18.4% |
| hub at an intermediate node | 80.6% | 80.3% | 78.1% |
| hubs passed, mean over the questions that pass one | 1.11 | 1.19 | 1.12 |
| gold path through a node with > 1,000 edges | 41.1% | 37.8% | 37.7% |
| gold path through a node with > 10,000 edges | 0.7% | 0.1% | 0.0% |
| degree of the passed nodes, median / 90th percentile / max | 24 / 1,775 / 35,378 | 26 / 1,151 / 10,636 | 28 / 1,709 / 9,476 |
| degree of the passed hubs, median / 90th percentile | 871 / 2,735 | 675 / 2,358 | 723 / 2,442 |
| largest degree passed per question, median / 90th percentile | 822 / 2,710 | 691 / 2,405 | 715 / 2,442 |

Percentages are of the questions with a gold path.

The hop limit L = 4 of the paper covers the answer distance (`facts` of `questions.jsonl`) of 99.9% of the cwq-eval questions (897 of 898); 99.9% on cwq-train, 100% on cwq-test.
