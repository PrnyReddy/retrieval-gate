"""Command line: eval, gate, sweep, report."""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import data, metrics, report
from .retrieve import STRATEGIES, Pipeline

RESULTS = Path("results")
SWEEP_LIMITS = (0, 1000, 500, 250)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1) + "\n")


def load_config(path, overrides):
    config = read_json(path)
    for item in overrides:
        key, _, value = item.partition("=")
        if key not in config or key == "gate":
            raise SystemExit(f"--set: unknown key {key!r}")
        try:
            config[key] = type(config[key])(value)
        except ValueError:
            raise SystemExit(f"--set: {key} needs a {type(config[key]).__name__}, got {value!r}")
    return config


def evaluate(pipeline, strategy, queries, qrels):
    """Run every query one at a time, so the latency numbers mean something."""
    pipeline.search(next(iter(queries.values())), strategy)  # warm up: load models and vectors
    per_query, rankings, millis = {}, {}, []
    for query_id, text in queries.items():
        start = time.perf_counter()
        ranked = pipeline.search(text, strategy)
        millis.append((time.perf_counter() - start) * 1000)
        rankings[query_id] = ranked[:10]
        per_query[query_id] = metrics.score(ranked, qrels[query_id])
    return {
        "metrics": {
            m: round(float(np.mean([s[m] for s in per_query.values()])), 4) for m in metrics.METRICS
        },
        "p50_ms": round(float(np.percentile(millis, 50)), 1),
        "p95_ms": round(float(np.percentile(millis, 95)), 1),
        "per_query": per_query,
        "rankings": rankings,
    }


def cmd_eval(config, args):
    docs, queries, qrels = data.load()
    pipeline = Pipeline(docs, config)
    runs = {}
    print(f"{len(docs)} docs, {len(queries)} queries")
    print(f"{'strategy':8} " + " ".join(f"{m:>10}" for m in metrics.METRICS) + "   p50 ms   p95 ms")
    for strategy in STRATEGIES:
        run = runs[strategy] = evaluate(pipeline, strategy, queries, qrels)
        print(
            f"{strategy:8} "
            + " ".join(f"{run['metrics'][m]:10.4f}" for m in metrics.METRICS)
            + f" {run['p50_ms']:8.1f} {run['p95_ms']:8.1f}",
            flush=True,
        )

    def ndcgs(name):
        return [runs[name]["per_query"][q]["ndcg@10"] for q in queries]

    comparisons = []
    print("\nnDCG@10 change, 95% bootstrap interval:")
    pairs = (("bm25", "dense"), ("dense", "hybrid"), ("bm25", "hybrid"), ("hybrid", "rerank"))
    for before, after in pairs:
        delta, low, high = metrics.bootstrap_delta(ndcgs(before), ndcgs(after))
        comparisons.append({"from": before, "to": after, "delta": delta, "low": low, "high": high})
        verdict = "real" if low > 0 or high < 0 else "could be noise"
        print(f"  {before} -> {after}: {delta:+.4f} [{low:+.4f}, {high:+.4f}] {verdict}")

    used = {d for run in runs.values() for ranked in run["rankings"].values() for d in ranked}
    used |= {d for rel in qrels.values() for d in rel}
    write_json(
        RESULTS / "results.json",
        {
            "config": config,
            "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
            "corpus_size": len(docs),
            "queries": queries,
            "qrels": qrels,
            "titles": {d: docs[d][0] for d in sorted(used)},
            "runs": runs,
            "comparisons": comparisons,
        },
    )


def cmd_gate(config, args):
    gate = config["gate"]
    docs, queries, qrels = data.load()
    run = evaluate(Pipeline(docs, config), gate["strategy"], queries, qrels)
    current = run["metrics"]
    snapshot = {"strategy": gate["strategy"], "queries": len(queries), "metrics": current}

    if args.update:
        write_json(args.baseline, snapshot)
        print(f"baseline written to {args.baseline}: {current}")
        return 0
    if not Path(args.baseline).exists():
        print(f"no baseline at {args.baseline}; create one with: gate --update", file=sys.stderr)
        return 2

    baseline = read_json(args.baseline)
    for key in ("strategy", "queries"):
        if baseline[key] != snapshot[key]:
            print(
                f"baseline {key} is {baseline[key]!r} but this run is {snapshot[key]!r}; "
                "the numbers are not comparable",
                file=sys.stderr,
            )
            return 2

    failed = metrics.regressions(current, baseline["metrics"], gate["max_drop"])
    failed_names = {name for name, _, _ in failed}
    print(f"gate: {gate['strategy']}, allowed drop {gate['max_drop']}")
    for name, was in baseline["metrics"].items():
        mark = "FAIL" if name in failed_names else "ok"
        print(f"  {name:11} {was:.4f} -> {current[name]:.4f}  {mark}")
    if failed:
        print("retrieval quality regressed", file=sys.stderr)
        return 1
    print("passed")
    return 0


def cmd_sweep(config, args):
    """What does embedding less text (cheaper) do to dense retrieval quality?"""
    docs, queries, qrels = data.load()
    rows, full_tokens, full_scores = [], None, None
    for limit in SWEEP_LIMITS:
        pipeline = Pipeline(docs, {**config, "embed_chars": limit})
        tokens = pipeline.embedder.token_count(pipeline.embed_inputs())
        run = evaluate(pipeline, "dense", queries, qrels)
        scores = [run["per_query"][q]["ndcg@10"] for q in queries]
        if full_tokens is None:
            full_tokens, full_scores = tokens, scores
        delta, low, high = metrics.bootstrap_delta(full_scores, scores)
        rows.append(
            {
                "embed_chars": limit,
                "tokens": tokens,
                "tokens_saved": round(1 - tokens / full_tokens, 4),
                **run["metrics"],
                "delta": delta,
                "low": low,
                "high": high,
            }
        )
        print(
            f"chars={limit or 'all':>5}  tokens={tokens:>9}  saved={rows[-1]['tokens_saved']:6.1%}  "
            f"ndcg@10={run['metrics']['ndcg@10']:.4f}  delta={delta:+.4f} [{low:+.4f}, {high:+.4f}]",
            flush=True,
        )
    write_json(RESULTS / "sweep.json", rows)


def cmd_report(config, args):
    sweep = RESULTS / "sweep.json"
    if not (RESULTS / "results.json").exists():
        raise SystemExit("run eval first")
    html = report.render(
        read_json(RESULTS / "results.json"), read_json(sweep) if sweep.exists() else []
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="retrieval_gate", description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("eval", help="score all four strategies").set_defaults(run=cmd_eval)
    gate = commands.add_parser("gate", help="exit 1 if quality fell below the baseline")
    gate.add_argument("--baseline", default="baseline.json")
    gate.add_argument("--update", action="store_true", help="record the current numbers")
    gate.set_defaults(run=cmd_gate)
    commands.add_parser("sweep", help="embedding cost vs quality").set_defaults(run=cmd_sweep)
    page = commands.add_parser("report", help="build the static HTML report")
    page.add_argument("--out", default="docs/index.html")
    page.set_defaults(run=cmd_report)
    args = parser.parse_args(argv)
    return args.run(load_config(args.config, args.set), args) or 0


if __name__ == "__main__":
    sys.exit(main())
