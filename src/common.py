"""Paths and loaders shared by the scripts in src/."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"

CWQ_ROG = RAW / "cwq" / "rog"            # RoG release: one Freebase subgraph per question
CWQ_ORIGINAL = RAW / "cwq" / "original"  # original release: SPARQL and compositionality type

# Freebase identifiers without a name (m.0abc, g.11xyz) appear as node strings in the RoG graphs.
UNNAMED = re.compile(r"^[mg]\.[0-9a-z_]+$")


def is_unnamed(node):
    return UNNAMED.match(node) is not None


def cwq_shards(split="test"):
    """The parquet files of one RoG-cwq split, in order."""
    files = sorted(CWQ_ROG.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split} shards in {CWQ_ROG}; run src/download.py")
    return files


def load_cwq(split="test"):
    """RoG-cwq questions of one split (train, validation or test), one row per question.

    Columns: id, question, answer, q_entity, a_entity, graph (list of [head, relation, tail]), choices.
    """
    return pd.concat([pd.read_parquet(f) for f in cwq_shards(split)], ignore_index=True).drop_duplicates("id")


def load_cwq_original(split="test"):
    """Original ComplexWebQuestions (train, dev or test), with SPARQL and compositionality_type."""
    return pd.read_json(CWQ_ORIGINAL / f"ComplexWebQuestions_{split}.json")

