from kb.tools import KnowledgeTools


def test_search_returns_fragments_with_sources(tools):
    result = tools.search_knowledge("гарячі страви роздача температура")
    assert result.startswith("<fragment")
    assert 'source="[[Гарячі страви#' in result
    body = [line for line in result.splitlines() if not line.startswith(("<fragment", "</"))]
    assert body and not any("[[" in line for line in body)


def test_threshold_gives_not_found(tools):
    strict = KnowledgeTools(tools.store, tools.vault, max_distance=0.01)
    assert strict.search_knowledge("рецепт борщу").startswith("NOT_FOUND")


def test_read_note_and_errors(tools):
    assert 'path="Безпечність/Правило 4 годин.md"' in tools.read_note("Правило 4 годин")
    assert tools.read_note("Неіснуюча").startswith("NOT_FOUND")
    assert tools.read_note("../../.ssh/id_rsa").startswith("ERROR")
    assert tools.read_note("/etc/passwd").startswith("ERROR")


def test_read_note_is_truncated(tools):
    short = KnowledgeTools(tools.store, tools.vault, max_note_chars=50)
    assert short.read_note("Гарячі страви").count("[...truncated]") == 1


def test_write_note_requires_confirmation(tools):
    assert tools.write_note("Ідея", "текст").startswith("DENIED")
    assert not (tools.vault / "Inbox" / "Ідея.md").exists()


def test_write_note_only_in_inbox(tools):
    tools.confirm = lambda path, content: True
    result = tools.write_note("Ідея на завтра", "перевірити пороги")
    assert result == "WRITTEN: Inbox/Ідея на завтра.md"
    text = (tools.vault / "Inbox" / "Ідея на завтра.md").read_text(encoding="utf-8")
    assert "tags: [inbox]" in text and "перевірити пороги" in text
    assert tools.write_note("Ідея на завтра", "ще раз").startswith("ERROR: note")
    for bad in ["../Платформа/Magic Box", "Зберігання/Супи", "/etc/passwd", ".hidden"]:
        assert tools.write_note(bad, "x").startswith("ERROR"), bad
    assert tools.write_note("Довга", "x" * 3000).startswith("ERROR: content")


def test_confirmation_sees_path_and_content(tools):
    seen = {}

    def confirm(path, content):
        seen.update(path=path, content=content)
        return False

    tools.confirm = confirm
    tools.write_note("Перевірка", "вміст")
    assert seen == {"path": "Inbox/Перевірка.md", "content": "вміст"}
