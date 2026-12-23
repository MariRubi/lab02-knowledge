from agent.errors import InvalidJSONError
from agent.loop import run_agent


def scripted(decisions):
    queue = iter(decisions)

    def decide(goal, observations, step, max_steps):
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return item

    return decide


def test_search_read_finish(tools):
    decide = scripted([
        {"action": "search_knowledge", "arguments": {"query": "правило 4 годин"}},
        {"action": "read_note", "arguments": {"path": "Безпечність/Правило 4 годин.md"}},
        {"action": "finish", "arguments": {"answer": "Не більше 4 годин [[Правило 4 годин]]"}},
    ])
    state = run_agent("Скільки можна тримати без холодильника?", tools, decide=decide,
                      verbose=False)
    assert state.stop_reason == "finish" and state.llm_calls == 3 and state.actions == 2
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith("<note")


SEARCH = {"action": "search_knowledge", "arguments": {"query": "салати"}}
FINISH = {"action": "finish", "arguments": {"answer": "ok"}}


def test_finish_without_kb_action_is_rejected(tools):
    decide = scripted([FINISH, SEARCH, FINISH])
    state = run_agent("Як приготувати борщ?", tools, decide=decide, verbose=False)
    assert state.observations[0].startswith("ERROR: finish before consulting")
    assert [r["action"] for r in state.trace] == ["rejected", "search_knowledge", "finish"]
    assert state.stop_reason == "finish"


def test_rejected_action_becomes_observation(tools):
    decide = scripted([
        {"action": "delete_note", "arguments": {"path": "Зберігання/Хліб і випічка.md"}},
        SEARCH, FINISH,
    ])
    state = run_agent("Тест", tools, decide=decide, verbose=False)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "Зберігання" / "Хліб і випічка.md").exists()


def test_path_traversal_becomes_error_observation(tools):
    decide = scripted([
        {"action": "read_note", "arguments": {"path": "../../.ssh/id_rsa"}},
        FINISH,
    ])
    state = run_agent("Тест", tools, decide=decide, verbose=False)
    assert state.observations[0].startswith("ERROR: path outside the vault")


def test_max_steps(tools):
    def endless(*_):
        return {"action": "search_knowledge", "arguments": {"query": "салати"}}

    state = run_agent("Цикл", tools, decide=endless, max_steps=3, verbose=False)
    assert state.stop_reason == "max_steps" and state.step == 3


def test_long_observation_is_truncated(tools, monkeypatch):
    import agent.loop as loop

    monkeypatch.setattr(loop, "MAX_OBSERVATION_CHARS", 40)
    decide = scripted([
        {"action": "read_note", "arguments": {"path": "Гарячі страви"}},
        FINISH,
    ])
    state = run_agent("Тест", tools, decide=decide, verbose=False)
    assert state.observations[0].endswith("[...truncated]")


def test_invalid_json_is_retried_within_step(tools):
    decide = scripted([
        InvalidJSONError("invalid JSON"),
        SEARCH, FINISH,
    ])
    state = run_agent("Тест", tools, decide=decide, verbose=False)
    assert state.trace[0]["llm_calls"] == 2 and state.llm_calls == 3


def test_critical_error_stops_agent(tools):
    decide = scripted([ConnectionError("no network")])
    state = run_agent("Тест", tools, decide=decide, verbose=False)
    assert state.stop_reason == "critical_error"


def test_finish_after_write_note_is_allowed(tools):
    tools.confirm = lambda path, content: True
    write = {"action": "write_note", "arguments": {"title": "Ідея", "content": "текст"}}
    state = run_agent("Запиши нотатку Ідея", tools, decide=scripted([write, FINISH]),
                      verbose=False)
    assert state.observations[0] == "WRITTEN: Inbox/Ідея.md"
    assert [r["action"] for r in state.trace] == ["write_note", "finish"]


def test_denied_write_then_finish(tools):
    write = {"action": "write_note", "arguments": {"title": "Ідея", "content": "текст"}}
    state = run_agent("Запиши нотатку Ідея", tools, decide=scripted([write, FINISH]),
                      verbose=False)
    assert state.observations[0].startswith("DENIED")
    assert state.stop_reason == "finish"
    assert not (tools.vault / "Inbox").exists()
