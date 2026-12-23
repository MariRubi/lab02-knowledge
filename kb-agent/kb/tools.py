import datetime
import re
from collections.abc import Callable
from pathlib import Path

from .store import KnowledgeStore, make_client
from .vault import parse_note, resolve_note_path, strip_wikilinks

NOT_FOUND = "NOT_FOUND"
INBOX = "Inbox"
MAX_WRITE_CHARS = 2000
SAFE_TITLE = re.compile(r"^[\w][\w \-.,()']{0,79}$")

ConfirmFn = Callable[[str, str], bool]


class KnowledgeTools:
    def __init__(self, store: KnowledgeStore, vault: Path, top_k: int = 4,
                 max_distance: float = 0.45, max_note_chars: int = 4000,
                 confirm: ConfirmFn | None = None):
        self.store, self.vault = store, vault
        self.top_k, self.max_distance = top_k, max_distance
        self.max_note_chars = max_note_chars
        self.confirm = confirm

    def search_knowledge(self, query: str, tag: str | None = None) -> str:
        hits = self.store.search(query, self.top_k, tag)
        relevant = [h for h in hits if h.distance <= self.max_distance]
        if not relevant:
            best = f"{hits[0].distance:.3f}" if hits else "n/a"
            return (f"{NOT_FOUND}: no notes closer than {self.max_distance} "
                    f"for query '{query}' (best distance: {best}).")
        return "\n".join(
            f'<fragment source="[[{h.title}#{h.heading.split(" > ")[-1]}]]" '
            f'path="{h.path}" distance="{h.distance:.3f}">\n'
            f"{strip_wikilinks(h.text)}\n</fragment>"
            for h in relevant)

    def read_note(self, path: str) -> str:
        try:
            file = resolve_note_path(self.vault, path)
        except ValueError as exc:
            return f"ERROR: {exc}"
        except FileNotFoundError:
            return f"{NOT_FOUND}: note '{path}' does not exist."
        note = parse_note(self.vault, file)
        text = strip_wikilinks(note.body).strip()
        if len(text) > self.max_note_chars:
            text = text[:self.max_note_chars] + "\n[...truncated]"
        links = ", ".join(note.links) or "none"
        return (f'<note source="[[{note.title}]]" path="{note.path}" '
                f'tags="{", ".join(note.tags)}" links="{links}">\n{text}\n</note>')


    def write_note(self, title: str, content: str) -> str:
        title = title.strip()
        if not SAFE_TITLE.match(title) or ".." in title:
            return f"ERROR: invalid note title {title!r}"
        if len(content) > MAX_WRITE_CHARS:
            return f"ERROR: content longer than {MAX_WRITE_CHARS} characters"
        target = (self.vault / INBOX / f"{title}.md").resolve()
        if target.parent != (self.vault / INBOX).resolve():
            return f"ERROR: path outside {INBOX}/"
        if target.exists():
            return f"ERROR: note '{INBOX}/{title}.md' already exists"
        relative = f"{INBOX}/{title}.md"
        if self.confirm is None or not self.confirm(relative, content):
            return f"DENIED: the user did not confirm writing '{relative}'"
        today = datetime.date.today().isoformat()
        target.parent.mkdir(exist_ok=True)
        target.write_text(
            f'---\ntags: [inbox]\nsource: "agent"\nupdated: {today}\n---\n'
            f"# {title}\n\n{content.strip()}\n", encoding="utf-8")
        return f"WRITTEN: {relative}"


def ask_in_terminal(path: str, content: str) -> bool:
    print(f"\nАгент хоче створити нотатку {path}:\n{'-' * 40}\n{content}\n{'-' * 40}")
    return input("Дозволити запис? [y/N]: ").strip().lower() in {"y", "yes", "т", "так"}


def build_tools(confirm: ConfirmFn | None = None) -> KnowledgeTools:
    from .config import load_config
    from .embedder import GeminiEmbedder

    cfg = load_config()
    client = make_client(cfg.chroma_path, cfg.chroma_host, cfg.chroma_port)
    store = KnowledgeStore(GeminiEmbedder(cfg.embed_model, cfg.embed_dim),
                           cfg.collection, client=client)
    return KnowledgeTools(store, cfg.vault_path, cfg.top_k, cfg.max_distance,
                          confirm=confirm)
