import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore

from .conftest import NOTES_IN_VAULT


def test_index_then_search(vault, store):
    report = index_vault(vault, store)
    assert report.added == NOTES_IN_VAULT and store.count() == report.chunks
    hits = store.search("холодні салати холодильник днів", k=3)
    assert hits[0].path == "Зберігання/Холодні салати.md"


def test_incremental_reindex(vault, store):
    index_vault(vault, store)
    assert index_vault(vault, store).unchanged == NOTES_IN_VAULT
    note = vault / "Зберігання" / "Гарячі страви.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nНовий абзац.\n", encoding="utf-8")
    (vault / "Зберігання" / "Хліб і випічка.md").unlink()
    report = index_vault(vault, store)
    assert (report.updated, report.deleted, report.unchanged) == (1, 1, NOTES_IN_VAULT - 2)
    assert "Зберігання/Хліб і випічка.md" not in store.indexed_hashes()


def test_tag_filter(vault, store):
    index_vault(vault, store)
    hits = store.search("правила", k=5, tag="безпечність")
    assert hits and all(h.path.startswith("Безпечність/") for h in hits)


def test_embedder_mismatch_is_detected(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    KnowledgeStore(HashEmbedder(dim=256), "kb_one", client=client)
    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(dim=128), "kb_one", client=client)


def test_make_client_persistent_without_host(tmp_path):
    from kb.store import make_client

    client = make_client(tmp_path / "db")
    assert client.list_collections() == []


def test_gemini2_prefixes():
    from kb.embedder import Gemini2Embedder

    assert Gemini2Embedder.format_query("супи") == "task: search result | query: супи"
    assert Gemini2Embedder.format_document("текст") == "title: none | text: текст"
