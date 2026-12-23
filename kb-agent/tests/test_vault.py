import pytest

from kb.vault import iter_notes, parse_note, resolve_note_path, strip_wikilinks

from .conftest import NOTES_IN_VAULT


def test_parse_properties_tags_links(vault):
    note = parse_note(vault, vault / "Зберігання" / "Гарячі страви.md")
    assert note.tags == ["зберігання", "tcs"]
    assert note.aliases == ["Гарячі готові страви"]
    assert note.links == ["Небезпечна зона температур", "Правило 4 годин"]
    assert note.path == "Зберігання/Гарячі страви.md"
    assert len(note.content_hash) == 64


def test_service_folders_are_skipped(vault):
    paths = [n.path for n in iter_notes(vault)]
    assert len(paths) == NOTES_IN_VAULT
    assert not any(p.startswith(("_", ".")) for p in paths)


def test_strip_wikilinks():
    text = "[[Гарячі страви]], [[Холодні салати|салатів]], [[Правило 4 годин#Що робити]]"
    assert strip_wikilinks(text) == "Гарячі страви, салатів, Правило 4 годин"


@pytest.mark.parametrize("name", ["Зберігання/Хліб і випічка.md", "Зберігання/Хліб і випічка",
                                  "Хліб і випічка", "[[Хліб і випічка#Правило часу]]"])
def test_resolve_note_path_variants(vault, name):
    assert resolve_note_path(vault, name).name == "Хліб і випічка.md"


@pytest.mark.parametrize("name", ["../../etc/passwd", "/etc/passwd", "../outside.md"])
def test_resolve_note_path_blocks_traversal(vault, name):
    with pytest.raises(ValueError):
        resolve_note_path(vault, name)


def test_resolve_note_path_missing_and_template(vault):
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "Суші")
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "_templates/Нотатка.md")
