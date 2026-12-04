"""BEIR SciFact loader. Zip members are read in place; nothing is extracted to disk."""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
ZIP_PATH = Path("data/scifact/scifact.zip")


def fetch(path=ZIP_PATH, sha256=SHA256):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise SystemExit(f"{path}: checksum mismatch (got {digest}). Delete the file and retry.")
    return path


def load(path=ZIP_PATH, sha256=SHA256):
    """Return (docs, queries, qrels) for the test split.

    docs: {doc_id: (title, text)}, queries: {query_id: text},
    qrels: {query_id: {doc_id: relevance}}
    """
    with zipfile.ZipFile(fetch(path, sha256)) as archive:

        def lines(name):
            with archive.open(f"scifact/{name}") as member:
                yield from io.TextIOWrapper(member, encoding="utf-8")

        docs = {}
        for line in lines("corpus.jsonl"):
            row = json.loads(line)
            docs[row["_id"]] = (row["title"], row["text"])

        all_queries = {row["_id"]: row["text"] for row in map(json.loads, lines("queries.jsonl"))}

        qrels = {}
        rows = lines("qrels/test.tsv")
        next(rows)  # header
        for line in rows:
            query_id, doc_id, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(query_id, {})[doc_id] = int(score)

    return docs, {q: all_queries[q] for q in qrels}, qrels
