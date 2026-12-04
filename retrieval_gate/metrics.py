"""Ranking metrics, paired bootstrap, and the regression check."""

import math

import numpy as np

METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10")


def ndcg(ranked, relevant, k):
    """Linear gain, log2 discount (the trec_eval definition)."""
    dcg = sum(relevant.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(gain / math.log2(i + 2) for i, gain in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked, relevant, k):
    return next((1 / (i + 1) for i, doc in enumerate(ranked[:k]) if doc in relevant), 0.0)


def score(ranked, relevant):
    return {
        "ndcg@10": ndcg(ranked, relevant, 10),
        "recall@10": recall(ranked, relevant, 10),
        "recall@100": recall(ranked, relevant, 100),
        "mrr@10": mrr(ranked, relevant, 10),
    }


def bootstrap_delta(before, after, samples=10_000, seed=0):
    """Mean of (after - before) per query, with a 95% interval from resampling queries."""
    diff = np.asarray(after) - np.asarray(before)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (samples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def regressions(current, baseline, max_drop):
    """Metrics that fell by more than max_drop (absolute). A missing metric raises KeyError."""
    return [
        (name, was, current[name])
        for name, was in baseline.items()
        if current[name] < was - max_drop - 1e-9
    ]
