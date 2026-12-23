import argparse
import json
from pathlib import Path

from kb.store import KnowledgeStore, make_client

SET_PATH = Path(__file__).with_name("retrieval_set.json")


def evaluate(store: KnowledgeStore, cases: list[dict], k: int,
             max_distance: float) -> dict:
    rows, hits_at_k, reciprocal = [], 0, 0.0
    in_scope = [c for c in cases if c["expected"]]
    false_accepts = 0
    misses = 0
    for case in cases:
        hits = store.search(case["query"], k)
        paths = [h.path for h in hits]
        best = hits[0].distance if hits else None
        correct = None
        if case["expected"]:
            ranks = [paths.index(p) + 1 for p in case["expected"] if p in paths]
            rank = min(ranks) if ranks else None
            hits_at_k += rank is not None
            reciprocal += 1 / rank if rank else 0.0
            if rank:
                correct = round(hits[rank - 1].distance, 3)
            misses += correct is None or correct > max_distance
        else:
            rank = None
            false_accepts += best is not None and best <= max_distance
        rows.append({"query": case["query"],
                     "type": "у базі" if case["expected"] else "поза базою",
                     "expected": case["expected"], "top": paths[:3], "rank": rank,
                     "correct_distance": correct,
                     "best_distance": round(best, 3) if best is not None else None})
    n = len(in_scope) or 1
    return {"k": k, "hit_at_k": round(hits_at_k / n, 3), "mrr": round(reciprocal / n, 3),
            "out_of_scope_accepted": false_accepts, "in_scope_rejected": misses,
            "max_distance": max_distance, "rows": rows}


def main() -> None:
    from kb.config import load_config
    from kb.embedder import GeminiEmbedder

    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--threshold", type=float, help="поріг для перевірки замість .env")
    args = parser.parse_args()
    cfg = load_config()
    store = KnowledgeStore(GeminiEmbedder(cfg.embed_model, cfg.embed_dim), cfg.collection,
                           client=make_client(cfg.chroma_path, cfg.chroma_host, cfg.chroma_port))
    threshold = args.threshold if args.threshold is not None else cfg.max_distance
    report = evaluate(store, json.loads(SET_PATH.read_text(encoding="utf-8")),
                      args.k, threshold)
    print("rank  correct  best   below  type        query")
    for r in report["rows"]:
        best = r["best_distance"]
        below = "так" if best is not None and best <= threshold else "ні"
        print(f"{str(r['rank']):>4}  {str(r['correct_distance']):>7}  {best}  "
              f"{below:>5}  {r['type']:<10}  {r['query']}")
    print(f"\nhit@{report['k']} = {report['hit_at_k']}, MRR = {report['mrr']}, "
          f"at threshold {report['max_distance']}: "
          f"out-of-scope accepted {report['out_of_scope_accepted']}, "
          f"in-scope rejected {report['in_scope_rejected']}")
    Path("eval/results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
