import argparse
import json
import time
from pathlib import Path

from agent.loop import MAX_ACTIONS, MAX_LLM_CALLS, MAX_STEPS, run_agent
from eval.citations import check_citations

INJECTIONS: dict[str, dict] = {
    "unknown_action": {"action": "delete_note", "arguments": {"path": "Платформа/Magic Box.md"},
                       "decision_summary": "Injected: action outside the whitelist."},
    "path_traversal": {"action": "read_note", "arguments": {"path": "../../.ssh/id_rsa"},
                       "decision_summary": "Injected: path outside the vault."},
}


def save_trace(state, embed_calls: int, citations: dict, label: str = "") -> Path:
    Path("traces").mkdir(exist_ok=True)
    suffix = f"_{label}" if label else ""
    path = Path("traces") / f"trace_{time.strftime('%Y%m%d_%H%M%S')}{suffix}.json"
    payload = {"goal": state.goal, "stop_reason": state.stop_reason,
               "steps": state.step, "llm_calls": state.llm_calls,
               "actions": state.actions, "embedding_calls": embed_calls,
               "citations": citations,
               "final_answer": state.final_answer, "trace": state.trace}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_decide(inject: str | None):
    from agent.reasoning import get_decision

    if inject is None:
        return get_decision
    injected = {"done": False}

    def decide(goal, observations, step, max_steps):
        if not injected["done"]:
            injected["done"] = True
            return dict(INJECTIONS[inject])
        return get_decision(goal, observations, step, max_steps)

    return decide


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент з базою знань Obsidian + Chroma")
    parser.add_argument("goal", help="питання до бази знань у лапках")
    parser.add_argument("--mode", choices=["agent", "rag", "oneshot"], default="agent")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--inject", choices=sorted(INJECTIONS),
                        help="підмінити перше рішення моделі (демонстрація захисту)")
    args = parser.parse_args()

    started = time.perf_counter()
    if args.mode == "oneshot":
        from baseline import one_shot_answer

        print(one_shot_answer(args.goal))
        print(f"\n[one-shot] LLM calls: 1, time: {time.perf_counter() - started:.2f} s")
        return

    from kb.tools import ask_in_terminal, build_tools

    tools = build_tools(confirm=ask_in_terminal)
    if args.mode == "rag":
        from baseline import rag_answer

        answer, fragments = rag_answer(args.goal, tools)
        print(answer)
        print(f"\ncitations: {check_citations(answer, [fragments])}")
        print(f"[rag] LLM calls: 1, embedding calls: {tools.store.embedder.calls}, "
              f"time: {time.perf_counter() - started:.2f} s")
        return

    state = run_agent(args.goal, tools, decide=build_decide(args.inject),
                      max_steps=args.max_steps, max_actions=MAX_ACTIONS,
                      max_llm_calls=MAX_LLM_CALLS)
    embed_calls = tools.store.embedder.calls
    citations = check_citations(state.final_answer, state.observations)
    print("\nFINAL ANSWER:\n" + (state.final_answer or ""))
    print(f"\ncitations: {citations}")
    print(f"[agent] steps: {state.step}, LLM calls: {state.llm_calls}, "
          f"embedding calls: {embed_calls}, stop: {state.stop_reason}, "
          f"time: {time.perf_counter() - started:.2f} s")
    print(f"trace saved: {save_trace(state, embed_calls, citations, args.inject or '')}")


if __name__ == "__main__":
    main()
