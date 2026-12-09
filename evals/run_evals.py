"""Retrieval ablation on the golden set.

    python -m evals.run_evals          # table only
    python -m evals.run_evals -v       # plus every question
"""
import argparse
import json
import logging
import time
from collections import defaultdict

from app import config
from app.retriever import encode_query, get_client, search

GOLDEN = config.ROOT / "evals" / "golden_rules.jsonl"
CONFIGS = [  # (name, mode, rerank, schedules)
    ("dense, with schedules", "dense", False, True),
    ("dense", "dense", False, False),
    ("sparse (BM25)", "sparse", False, False),
    ("hybrid (RRF)", "hybrid", False, False),
    ("dense + rerank", "dense", True, False),
    ("hybrid + rerank", "hybrid", True, False),
]


def load_golden() -> list[dict]:
    return [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]


def expected(g) -> set[str]:
    c = g["clause"]
    return set(c) if isinstance(c, list) else {c}


def run(golden, award, k, mode, rerank, schedules, verbose):
    """Returns overall recall, MRR, p50 latency and recall per question type."""
    hits, rr, times = 0, 0.0, []
    by_type = defaultdict(lambda: [0, 0])          # type -> [hits, total]
    for g in golden:
        t = time.perf_counter()
        res = search(g["q"], k=k, award=award, mode=mode, rerank=rerank, schedules=schedules)
        times.append(time.perf_counter() - t)
        found = [h.parent_clause for h in res]
        want = expected(g)
        rank = next((i + 1 for i, c in enumerate(found) if c in want), None)
        kind = g.get("type", "plain")
        by_type[kind][1] += 1
        if rank:
            hits, rr = hits + 1, rr + 1 / rank
            by_type[kind][0] += 1
        if verbose:
            print(f"  {('rank ' + str(rank)) if rank else 'MISS':7} want {sorted(want)} got {found} | {g['q']}")
    times.sort()
    n = len(golden)
    return hits / n, rr / n, times[n // 2], {t: h / tot for t, (h, tot) in by_type.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--award", default="MA000009")
    p.add_argument("-k", type=int, default=config.TOP_K)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    golden = load_golden()
    search("warm up", award=a.award, mode="hybrid", rerank=True)   # load models before timing

    rows = []
    for name, mode, rerank, schedules in CONFIGS:
        encode_query.cache_clear()   # fair latency: every config pays for its own embedding calls
        if a.verbose:
            print(f"\n{name}")
        rows.append((name, *run(golden, a.award, a.k, mode, rerank, schedules, a.verbose)))

    types = sorted({g.get("type", "plain") for g in golden})
    print(f"\n{len(golden)} questions, award {a.award}\n")
    print(f"| Config | Recall@{a.k} | MRR | p50 latency |\n|---|---|---|---|")
    for name, recall, mrr, p50, _ in rows:
        print(f"| {name} | {recall:.0%} | {mrr:.2f} | {p50 * 1000:.0f} ms |")

    print(f"\nRecall@{a.k} by question type\n")
    print("| Config | " + " | ".join(types) + " |\n|---|" + "---|" * len(types))
    for name, *_, per in rows:
        print(f"| {name} | " + " | ".join(f"{per.get(t, 0):.0%}" for t in types) + " |")
    get_client().close()


if __name__ == "__main__":
    main()