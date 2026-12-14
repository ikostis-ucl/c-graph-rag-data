"""Download ComplexWebQuestions into data/raw/. Files already present are skipped.

ComplexWebQuestions
  data/raw/cwq/rog/       RoG release (Luo et al., ICLR 2024), huggingface.co/datasets/rmanluo/RoG-cwq:
                          per question, the question and answer entities and a Freebase subgraph.
  data/raw/cwq/original/  original release (Talmor and Berant, NAACL 2018): SPARQL query and
                          compositionality type per question. Same question ids as RoG.

Run from the repository root:  uv run src/download.py
"""
import json
import urllib.request

from common import CWQ_ORIGINAL, CWQ_ROG

HF = "https://huggingface.co/datasets"
CWQ_DROPBOX = "https://www.dropbox.com/sh/7pkwkrfnwqhsnpo"
CWQ_ORIGINAL_FILES = {
    "ComplexWebQuestions_train.json": "AAAIHeWX0cPpbpwK6w06BCxva",
    "ComplexWebQuestions_dev.json": "AADH8beLbOUWxwvY_K38E3ADa",
    "ComplexWebQuestions_test.json": "AABr4ysSy_Tg8Wfxww4i_UWda",
}


def fetch(url, path):
    if path.exists():
        print("present ", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("download", path)
    tmp = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def rog_cwq_files():
    """Names of the RoG-cwq parquet shards, listed by the Hugging Face API."""
    with urllib.request.urlopen("https://huggingface.co/api/datasets/rmanluo/RoG-cwq/tree/main/data") as r:
        return [x["path"] for x in json.load(r)]


def main():
    for f in rog_cwq_files():
        fetch(f"{HF}/rmanluo/RoG-cwq/resolve/main/{f}", CWQ_ROG / f.split("/")[-1])

    for name, key in CWQ_ORIGINAL_FILES.items():
        fetch(f"{CWQ_DROPBOX}/{key}/{name}?dl=1", CWQ_ORIGINAL / name)


if __name__ == "__main__":
    main()
