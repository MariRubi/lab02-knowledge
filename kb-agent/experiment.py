import argparse
import csv
import json
import time
from pathlib import Path

from agent.loop import run_agent
from baseline import one_shot_answer, rag_answer
from eval.citations import check_citations
from kb.tools import build_tools
from main import save_trace

FIELDS = ["query_id", "type", "system", "run", "llm_calls", "embedding_calls",
          "actions", "trajectory", "seconds", "stop_reason", "cited", "valid",
          "grounded", "correctness_0_2", "hallucination", "answer"]


def run_one(system: str, query: dict, run: int, tools) -> dict:
    tools.store.embedder.calls = 0
    started = time.perf_counter()
    if system == "oneshot":
        answer = one_shot_answer(query["query"])
        cit = check_citations(answer, [])
        return {"llm_calls": 1, "embedding_calls": 0, "actions": 0, "trajectory": "-",
                "stop_reason": "-", "seconds": round(time.perf_counter() - started, 2),
                "answer": answer, **cit}
    if system == "rag":
        answer, fragments = rag_answer(query["query"], tools)
        cit = check_citations(answer, [fragments])
        return {"llm_calls": 1, "embedding_calls": tools.store.embedder.calls,
                "actions": 1, "trajectory": "search(question) -> generate",
                "stop_reason": "-", "seconds": round(time.perf_counter() - started, 2),
                "answer": answer, **cit}
    state = run_agent(query["query"], tools, verbose=False)
    cit = check_citations(state.final_answer, state.observations)
    save_trace(state, tools.store.embedder.calls, cit, f"exp_q{query['id']}_run{run}")
    trajectory = " -> ".join(
        "finish" if r["action"] == "finish"
        else f"{r['action']}({', '.join(str(v) for v in (r['arguments'] or {}).values())})"
        for r in state.trace)
    return {"llm_calls": state.llm_calls, "embedding_calls": tools.store.embedder.calls,
            "actions": state.actions, "trajectory": trajectory,
            "stop_reason": state.stop_reason,
            "seconds": round(time.perf_counter() - started, 2),
            "answer": state.final_answer, **cit}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--ids", type=int, nargs="*")
    parser.add_argument("--systems", nargs="*", default=["oneshot", "rag", "agent"],
                        choices=["oneshot", "rag", "agent"])
    parser.add_argument("--pause", type=float, default=5.0)
    args = parser.parse_args()

    queries = json.loads(Path("experiment/queries.json").read_text(encoding="utf-8"))
    if args.ids:
        queries = [q for q in queries if q["id"] in args.ids]
    tools = build_tools()

    out = Path("experiment") / f"results_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for query in queries:
            for system in args.systems:
                for run in range(1, args.repeats + 1):
                    print(f"q{query['id']} {query['type']} {system} run {run} ...", flush=True)
                    try:
                        row = run_one(system, query, run, tools)
                    except Exception as exc:
                        row = {"stop_reason": f"error: {type(exc).__name__}",
                               "answer": str(exc)}
                    writer.writerow({"query_id": query["id"], "type": query["type"],
                                     "system": system, "run": run, **row})
                    f.flush()
                    time.sleep(args.pause)
    print(f"results saved: {out}")


if __name__ == "__main__":
    main()
