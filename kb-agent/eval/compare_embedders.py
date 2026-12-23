import argparse
import json
from pathlib import Path

from eval.eval_retrieval import SET_PATH, evaluate
from kb.indexer import index_vault
from kb.store import KnowledgeStore, make_client


def separation(report: dict) -> dict:
    in_scope = [r["correct_distance"] for r in report["rows"] if r["type"] == "у базі"]
    missed = sum(d is None for d in in_scope)
    found = [d for d in in_scope if d is not None]
    out = [r["best_distance"] for r in report["rows"] if r["type"] == "поза базою"]
    max_in = max(found) if found else None
    min_out = min(out) if out else None
    false_accepts = sum(d <= max_in for d in out) if max_in is not None else len(out)
    threshold = None
    if max_in is not None and min_out is not None and max_in < min_out:
        threshold = round((max_in + min_out) / 2, 3)
    return {"missed_at_k": missed, "max_relevant": max_in, "min_irrelevant": min_out,
            "false_accepts": false_accepts, "suggested_threshold": threshold}


def build_embedders(cfg, names: list[str]):
    from kb.embedder import Gemini2Embedder, GeminiEmbedder, MiniLMEmbedder

    factories = {
        "all-MiniLM-L6-v2": lambda: (MiniLMEmbedder(), "kb_cmp_minilm"),
        "gemini-embedding-001": lambda: (GeminiEmbedder("gemini-embedding-001", cfg.embed_dim),
                                         "kb_cmp_gemini001"),
        "gemini-embedding-2": lambda: (Gemini2Embedder("gemini-embedding-2", cfg.embed_dim),
                                       "kb_cmp_gemini2"),
    }
    return [(name, *factories[name]()) for name in names]


def main() -> None:
    from kb.config import load_config

    parser = argparse.ArgumentParser(description="Порівняння моделей ембедингів")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--models", nargs="*",
                        default=["all-MiniLM-L6-v2", "gemini-embedding-001", "gemini-embedding-2"])
    args = parser.parse_args()

    cfg = load_config()
    client = make_client(cfg.chroma_path, cfg.chroma_host, cfg.chroma_port)
    cases = json.loads(SET_PATH.read_text(encoding="utf-8"))
    summary = []
    for name, embedder, collection in build_embedders(cfg, args.models):
        print(f"\n=== {name} ({embedder.name}), collection {collection}")
        store = KnowledgeStore(embedder, collection, client=client)
        print("index:", index_vault(cfg.vault_path, store, cfg.chunk_chars))
        report = evaluate(store, cases, args.k, cfg.max_distance)
        sep = separation(report)
        row = {"model": name, "dim": embedder.name.split(":")[-1],
               "hit_at_k": report["hit_at_k"], "mrr": report["mrr"], **sep}
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False))

    print(f"\n{'model':<22}{'hit@' + str(args.k):>7}{'MRR':>7}{'max rel':>9}"
          f"{'min irr':>9}{'false acc':>11}{'threshold':>11}")
    for r in summary:
        print(f"{r['model']:<22}{r['hit_at_k']:>7}{r['mrr']:>7}{str(r['max_relevant']):>9}"
              f"{str(r['min_irrelevant']):>9}{r['false_accepts']:>11}"
              f"{str(r['suggested_threshold']):>11}")
    print("\nfalse acc — запити поза базою, прийняті при порозі, що пропускає всі релевантні")
    Path("eval/compare_embedders.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
