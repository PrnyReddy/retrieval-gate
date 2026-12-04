"""Offline tests: no model or dataset downloads."""

import hashlib
import json
import math
import zipfile

import numpy as np
import pytest

from retrieval_gate import data, metrics, report
from retrieval_gate import __main__ as cli
from retrieval_gate.retrieve import BM25, Pipeline, rrf, tokenize, top

DOCS = {
    "cats": ("Cats", "Cats purr and sleep most of the day."),
    "dogs": ("Dogs", "Dogs bark and enjoy running outside."),
    "tax": ("Tax", "Income tax is filed once a year."),
}
CONFIG = {
    "embed_model": "fake",
    "rerank_model": "fake",
    "embed_chars": 0,
    "candidates": 10,
    "rrf_k": 60,
    "rerank_depth": 2,
}


class FakeEmbedder:
    """One axis per topic word, so similarity is predictable."""

    WORDS = ("cat", "dog", "tax")

    def __init__(self):
        self.passage_calls = 0

    def _vector(self, text):
        return np.array([text.lower().count(w) for w in self.WORDS], dtype=float)

    def passage_embed(self, texts):
        self.passage_calls += 1
        return [self._vector(t) for t in texts]

    def query_embed(self, text):
        return [self._vector(text)]


class FakeReranker:
    def rerank(self, query, texts):
        return [float(t.startswith("Dogs")) for t in texts]


def pipeline(tmp_path, **overrides):
    return Pipeline(DOCS, {**CONFIG, **overrides}, tmp_path, FakeEmbedder(), FakeReranker())


def test_ndcg_matches_hand_calculation():
    # Relevant docs at ranks 2 and 3, two relevant in total.
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert metrics.ndcg(["x", "a", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(expected)
    assert metrics.ndcg(["a", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(1.0)
    assert metrics.ndcg(["x"], {"a": 1}, 10) == 0.0


def test_recall_and_mrr():
    ranked, relevant = ["x", "a", "y", "b"], {"a": 1, "b": 1}
    assert metrics.recall(ranked, relevant, 2) == 0.5
    assert metrics.recall(ranked, relevant, 4) == 1.0
    assert metrics.mrr(ranked, relevant, 10) == 0.5
    assert metrics.mrr(ranked, relevant, 1) == 0.0


def test_bootstrap_separates_signal_from_noise():
    rng = np.random.default_rng(1)
    base = rng.random(300)
    _, low, _ = metrics.bootstrap_delta(base, base + 0.05)
    assert low > 0
    delta, low, high = metrics.bootstrap_delta(base, base[::-1])
    assert low < delta < high and low < 0 < high


def test_regressions_respect_tolerance():
    baseline = {"ndcg@10": 0.700, "mrr@10": 0.600}
    assert metrics.regressions({"ndcg@10": 0.690, "mrr@10": 0.650}, baseline, 0.01) == []
    failed = metrics.regressions({"ndcg@10": 0.689, "mrr@10": 0.600}, baseline, 0.01)
    assert [name for name, _, _ in failed] == ["ndcg@10"]
    with pytest.raises(KeyError):
        metrics.regressions({}, baseline, 0.01)


def test_tokenize_stems_and_drops_stop_words():
    assert tokenize("The cats are running") == ["cat", "run"]


def test_bm25_ranks_matching_doc_first_and_ignores_unknown_words():
    index = BM25([f"{t} {x}" for t, x in DOCS.values()])
    assert top(index.scores("running dogs"), 1) == [1]
    assert not index.scores("zebra").any()


def test_rrf_prefers_agreement():
    # "b" is second in both lists and beats items that appear in only one.
    assert rrf([["a", "b"], ["c", "b"]])[0] == "b"


def test_every_strategy_and_rerank_order(tmp_path):
    p = pipeline(tmp_path)
    for strategy in ("bm25", "dense", "hybrid"):
        assert p.search("why do cats purr", strategy)[0] == "cats"
    hybrid = p.search("cats and dogs", "hybrid")
    reranked = p.search("cats and dogs", "rerank")
    assert reranked[0] == "dogs"
    assert reranked[2:] == hybrid[2:]  # only the top rerank_depth is reordered
    with pytest.raises(ValueError):
        p.search("cats", "nope")


def test_vector_cache_is_reused_and_invalidated_by_truncation(tmp_path):
    first = pipeline(tmp_path)
    first.search("cats", "dense")
    again = pipeline(tmp_path)
    again.search("cats", "dense")
    assert (first.embedder.passage_calls, again.embedder.passage_calls) == (1, 0)
    cut = pipeline(tmp_path, embed_chars=4)
    cut.search("cats", "dense")
    assert cut.embedder.passage_calls == 1


def make_zip(path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "scifact/corpus.jsonl",
            "".join(json.dumps({"_id": k, "title": t, "text": x}) + "\n" for k, (t, x) in DOCS.items()),
        )
        z.writestr(
            "scifact/queries.jsonl",
            "".join(json.dumps({"_id": i, "text": q}) + "\n" for i, q in (("q1", "cats purr"), ("q2", "unused"))),
        )
        z.writestr("scifact/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq1\tcats\t1\nq1\tdogs\t0\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_loader_keeps_only_judged_queries_and_checks_hash(tmp_path):
    digest = make_zip(tmp_path / "s.zip")
    docs, queries, qrels = data.load(tmp_path / "s.zip", digest)
    assert docs["cats"] == DOCS["cats"]
    assert queries == {"q1": "cats purr"}
    assert qrels == {"q1": {"cats": 1}}
    with pytest.raises(SystemExit, match="checksum"):
        data.load(tmp_path / "s.zip", "0" * 64)


def test_gate_exit_codes(tmp_path, monkeypatch):
    docs = DOCS
    monkeypatch.setattr(cli.data, "load", lambda: (docs, {"q1": "cats purr"}, {"q1": {"cats": 1}}))
    monkeypatch.setattr(
        cli, "Pipeline", lambda d, c: Pipeline(d, c, tmp_path, FakeEmbedder(), FakeReranker())
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**CONFIG, "gate": {"strategy": "hybrid", "max_drop": 0.01}}))
    baseline = tmp_path / "baseline.json"
    run = ["--config", str(config), "gate", "--baseline", str(baseline)]

    assert cli.main(run) == 2  # no baseline yet
    assert cli.main([*run, "--update"]) == 0
    assert cli.main(run) == 0

    saved = json.loads(baseline.read_text())
    saved["metrics"]["ndcg@10"] += 0.5
    baseline.write_text(json.dumps(saved))
    assert cli.main(run) == 1  # quality fell

    saved["queries"] = 99
    baseline.write_text(json.dumps(saved))
    assert cli.main(run) == 2  # not comparable


def test_set_rejects_unknown_or_mistyped_keys(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**CONFIG, "gate": {}}))
    assert cli.load_config(config, ["rrf_k=10"])["rrf_k"] == 10
    for bad in ("nope=1", "rrf_k=abc", "gate=x"):
        with pytest.raises(SystemExit):
            cli.load_config(config, [bad])


def test_report_cannot_be_broken_out_of_by_dataset_text():
    results = {"runs": {}, "titles": {"d": "</script><img src=x onerror=alert(1)>"}}
    html = report.render(results, [])
    assert "<img src=x" not in html
    assert html.count("</script>") == 2  # only the template's own two blocks
