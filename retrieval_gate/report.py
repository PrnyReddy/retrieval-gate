"""One self-contained HTML file, so it can be opened locally or served by any static host."""

import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("report.html")
PLACEHOLDER = "/*DATA*/null"


def render(results, sweep):
    # per_query keeps only nDCG@10: the explorer needs nothing else, and the page stays small.
    runs = {
        name: {
            **{k: v for k, v in run.items() if k != "per_query"},
            "ndcg": {q: round(s["ndcg@10"], 4) for q, s in run["per_query"].items()},
        }
        for name, run in results["runs"].items()
    }
    payload = json.dumps({**results, "runs": runs, "sweep": sweep}, separators=(",", ":"))
    # Dataset text goes inside a <script> block: escape "<" so "</script>" cannot end it early.
    return TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, payload.replace("<", "\\u003c"))
