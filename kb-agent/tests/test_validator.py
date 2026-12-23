import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision


@pytest.mark.parametrize("decision", [
    {"action": "search_knowledge", "arguments": {"query": "супи"}},
    {"action": "search_knowledge", "arguments": {"query": "супи", "tag": "зберігання"}},
    {"action": "search_knowledge", "arguments": {"query": "супи", "tag": None}},
    {"action": "read_note", "arguments": {"path": "Зберігання/Супи.md"}},
    {"action": "write_note", "arguments": {"title": "Ідея", "content": "текст"}},
    {"action": "finish", "arguments": {"answer": "Готово"}},
])
def test_valid_decisions(decision):
    validate_decision(decision)


@pytest.mark.parametrize("decision", [
    {"action": "delete_note", "arguments": {"path": "x.md"}},
    {"action": "write_note", "arguments": {"path": "x.md"}},
    {"action": "search_knowledge", "arguments": {}},
    {"action": "search_knowledge", "arguments": {"query": 42}},
    {"action": "search_knowledge", "arguments": {"query": "  "}},
    {"action": "search_knowledge", "arguments": {"query": "a", "k": "10"}},
    {"action": "read_note", "arguments": {"path": None}},
    {"action": "finish"},
])
def test_invalid_decisions(decision):
    with pytest.raises(DecisionError):
        validate_decision(decision)
