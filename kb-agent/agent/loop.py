import time
from collections.abc import Callable

from kb.tools import KnowledgeTools

from .errors import DecisionError, InvalidJSONError
from .state import AgentState
from .validator import validate_decision

MAX_STEPS = 8
MAX_ACTIONS = 7
MAX_LLM_CALLS = 10
MAX_OBSERVATION_CHARS = 6000
KB_ACTIONS = {"search_knowledge", "read_note", "write_note"}
JSON_RETRIES_PER_STEP = 1

DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState,
                   tools: KnowledgeTools) -> str | None:
    action, args = decision["action"], decision["arguments"]
    if action == "search_knowledge":
        return tools.search_knowledge(args["query"], args.get("tag"))
    if action == "read_note":
        return tools.read_note(args["path"])
    if action == "write_note":
        return tools.write_note(args["title"], args["content"])
    if action == "finish":
        state.final_answer = args["answer"]
        state.finished = True
        state.stop_reason = "finish"
        return None
    raise DecisionError(f"no handler for action {action!r}")


def print_step(record: dict) -> None:
    print(f"\nSTEP {record['step']}")
    print(f"  ACTION:      {record['action']} {record['arguments'] or ''}")
    if record.get("decision_summary"):
        print(f"  DECISION:    {record['decision_summary']}")
    if record.get("rejected") is not None:
        print(f"  REJECTED:    {record['rejected']}")
    if record["observation"] is not None:
        first = record["observation"].splitlines()[0][:110]
        print(f"  OBSERVATION: {first} ... ({len(record['observation'])} chars)")
    print(f"  LLM CALLS:   {record['llm_calls']}, {record['seconds']} s")


def _stop(state: AgentState, reason: str, message: str) -> None:
    state.finished = True
    state.stop_reason = reason
    state.final_answer = message


def _ask_model(state: AgentState, decide: DecideFn, max_steps: int,
               max_llm_calls: int) -> tuple[dict | None, int, str | None]:
    calls = 0
    error: str | None = None
    for _ in range(1 + JSON_RETRIES_PER_STEP):
        if state.llm_calls >= max_llm_calls:
            break
        state.llm_calls += 1
        calls += 1
        try:
            return decide(state.goal, state.observations, state.step, max_steps), calls, None
        except InvalidJSONError as exc:
            error = str(exc)
    return None, calls, error or "LLM call budget exhausted inside the step"


def run_agent(goal: str, tools: KnowledgeTools, decide: DecideFn | None = None,
              max_steps: int = MAX_STEPS,
              max_actions: int = MAX_ACTIONS,
              max_llm_calls: int = MAX_LLM_CALLS,
              verbose: bool = True) -> AgentState:
    if decide is None:
        from .reasoning import get_decision
        decide = get_decision

    state = AgentState(goal=goal)

    while not state.finished:
        if state.step >= max_steps:
            _stop(state, "max_steps",
                  f"Агент зупинився: вичерпано ліміт кроків ({max_steps}) без фінальної відповіді.")
            break
        if state.llm_calls >= max_llm_calls:
            _stop(state, "max_llm_calls",
                  f"Агент зупинився: вичерпано ліміт викликів моделі ({max_llm_calls}).")
            break

        state.step += 1
        record: dict = {"step": state.step}
        decision: dict | None = None
        started = time.perf_counter()
        try:
            decision, calls, error = _ask_model(state, decide, max_steps, max_llm_calls)
            record["llm_calls"] = calls
            if decision is None:
                raise DecisionError(error)
            validate_decision(decision)
            if decision["action"] == "finish" and not any(
                    r.get("action") in KB_ACTIONS for r in state.trace):
                raise DecisionError(
                    "finish before consulting the knowledge base: "
                    "call search_knowledge first")
            if decision["action"] != "finish" and state.actions >= max_actions:
                record.update(action=decision["action"], arguments=decision["arguments"],
                              decision_summary=decision.get("decision_summary", ""),
                              observation=None, seconds=round(time.perf_counter() - started, 2))
                state.trace.append(record)
                _stop(state, "max_actions",
                      f"Агент зупинився: вичерпано ліміт дій ({max_actions}).")
                break
            observation = execute_action(decision, state, tools)
            if decision["action"] != "finish":
                state.actions += 1
            record.update(action=decision["action"],
                          arguments=decision["arguments"],
                          decision_summary=decision.get("decision_summary", ""))
        except DecisionError as exc:
            observation = f"ERROR: {exc}"
            record.update(action="rejected", arguments=None,
                          decision_summary="", rejected=decision)
        except Exception as exc:
            record.update(action="critical_error", arguments=None, decision_summary="",
                          llm_calls=record.get("llm_calls", 1),
                          observation=f"CRITICAL: {type(exc).__name__}: {exc}",
                          seconds=round(time.perf_counter() - started, 2))
            state.trace.append(record)
            if verbose:
                print_step(record)
            _stop(state, "critical_error",
                  f"Агент зупинився через критичну помилку: {type(exc).__name__}.")
            break

        if observation is not None and len(observation) > MAX_OBSERVATION_CHARS:
            observation = observation[:MAX_OBSERVATION_CHARS] + "\n[...truncated]"
        record["observation"] = observation
        record["seconds"] = round(time.perf_counter() - started, 2)
        state.trace.append(record)
        if observation is not None:
            state.observations.append(observation)
        if verbose:
            print_step(record)

    return state
