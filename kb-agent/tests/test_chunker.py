from kb.chunker import chunk_note, split_sections
from kb.vault import Note, parse_note


def test_chunks_follow_headings(vault):
    note = parse_note(vault, vault / "Зберігання" / "Холодні салати.md")
    chunks = chunk_note(note)
    assert [c.heading for c in chunks] == [
        "Холодні салати",
        "Холодні салати > Скільки зберігати в холодильнику",
        "Холодні салати > Температура холодного утримання",
    ]
    assert chunks[0].id == "Зберігання/Холодні салати.md::0"


def test_embed_text_has_context_without_brackets(vault):
    note = parse_note(vault, vault / "Зберігання" / "Холодні салати.md")
    last = chunk_note(note)[-1]
    assert last.embed_text.startswith("Нотатка: Холодні салати\nРозділ: ")
    assert "Теги: зберігання, tcs" in last.embed_text
    assert "[[" not in last.embed_text and "[[" in last.text


def test_long_section_is_split_on_paragraphs():
    body = "# Т\n\n" + "\n\n".join("абзац " + "слово " * 40 for _ in range(6))
    chunks = chunk_note(Note(path="T.md", title="Т", body=body), max_chars=600)
    assert len(chunks) > 1 and all(len(c.text) <= 600 for c in chunks)


def test_code_block_is_not_a_heading():
    sections = split_sections("# A\n```\n# not a heading\n```\n## B\ntext")
    assert [h for h, _ in sections] == ["A", "A > B"]
