"""Four retrieval strategies: BM25, dense, hybrid (RRF) and hybrid + cross-encoder rerank."""

import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from py_rust_stemmers import SnowballStemmer

STRATEGIES = ("bm25", "dense", "hybrid", "rerank")

# Lucene's default English stop word list.
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the "
    "their then there these they this to was will with".split()
)
_stemmer = SnowballStemmer("english")


def tokenize(text):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    return _stemmer.stem_words(words)


class BM25:
    """Okapi BM25 with Lucene's non-negative idf, over an in-memory inverted index."""

    def __init__(self, texts, k1=1.2, b=0.75):
        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1))
        postings = {}
        for doc, terms in enumerate(counts):
            for term, tf in terms.items():
                postings.setdefault(term, []).append((doc, tf))

        self.size = len(counts)
        self.index = {}
        for term, entries in postings.items():
            ids = np.array([d for d, _ in entries])
            tf = np.array([f for _, f in entries], dtype=np.float32)
            idf = math.log(1 + (self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            self.index[term] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def scores(self, query):
        out = np.zeros(self.size, dtype=np.float32)
        for term in tokenize(query):
            if term in self.index:
                ids, weights = self.index[term]
                out[ids] += weights
        return out


def top(scores, k):
    """Indices of the k highest scores; ties keep corpus order so runs repeat exactly."""
    return np.argsort(-scores, kind="stable")[:k].tolist()


def rrf(rankings, k=60):
    """Reciprocal rank fusion: combines ranks, so BM25 and cosine scales never mix."""
    fused = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda doc: (-fused[doc], doc))


class Pipeline:
    """Builds the indexes once, then answers queries with any strategy.

    embedder and reranker can be injected, which is how the tests run without models.
    """

    def __init__(self, docs, config, cache_dir=".cache", embedder=None, reranker=None):
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.ids = list(docs)
        self.texts = [f"{title}\n{text}" for title, text in docs.values()]
        self.bm25 = BM25(self.texts)
        self._embedder = embedder
        self._reranker = reranker
        self._vectors = None

    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(
                self.config["embed_model"], cache_dir=str(self.cache_dir / "models")
            )
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(
                self.config["rerank_model"], cache_dir=str(self.cache_dir / "models")
            )
        return self._reranker

    def embed_inputs(self):
        """The text actually sent to the embedding model. embed_chars=0 means no truncation."""
        limit = self.config.get("embed_chars", 0)
        return [t[:limit] for t in self.texts] if limit else self.texts

    @property
    def vectors(self):
        if self._vectors is None:
            inputs = self.embed_inputs()
            # Key on model + exact input text, so a changed corpus or truncation re-embeds.
            key = hashlib.sha256(
                "\x00".join([self.config["embed_model"], *inputs]).encode()
            ).hexdigest()[:16]
            path = self.cache_dir / f"vectors-{key}.npy"
            if path.exists():
                self._vectors = np.load(path)
            else:
                self._vectors = _unit(np.array(list(self.embedder.passage_embed(inputs))))
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self._vectors)
        return self._vectors

    def _lexical(self, query, k):
        scores = self.bm25.scores(query)
        return [d for d in top(scores, k) if scores[d] > 0]

    def _dense(self, query, k):
        vectors = self.vectors
        query_vector = _unit(np.array(list(self.embedder.query_embed(query))))[0]
        return top(vectors @ query_vector, k)

    def search(self, query, strategy, k=100):
        """Ranked doc ids, best first."""
        depth = self.config["candidates"]
        if strategy == "bm25":
            ranked = self._lexical(query, depth)
        elif strategy == "dense":
            ranked = self._dense(query, depth)
        elif strategy in ("hybrid", "rerank"):
            ranked = rrf(
                [self._lexical(query, depth), self._dense(query, depth)], self.config["rrf_k"]
            )
            if strategy == "rerank":
                ranked = self._rerank(query, ranked)
        else:
            raise ValueError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")
        return [self.ids[d] for d in ranked[:k]]

    def _rerank(self, query, ranked):
        head, tail = ranked[: self.config["rerank_depth"]], ranked[self.config["rerank_depth"] :]
        scores = np.array(list(self.reranker.rerank(query, [self.texts[d] for d in head])))
        return [head[i] for i in top(scores, len(head))] + tail


def _unit(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)
