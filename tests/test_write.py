import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from conftest import DownEmbedder, MakeKb

from llm_kb import write as write_mod
from llm_kb.config import MachineConfig
from llm_kb.errors import PathRefused, WriteRefused
from llm_kb.index import Index
from llm_kb.paths import sha256_hex
from llm_kb.service import KbService, trash_path
from llm_kb.write import find_secret

MachineCfg = Callable[..., MachineConfig]
KB_TOML = """
[[scopes]]
pattern = "projects/{project}/**"
scope = "project"
[[scopes]]
pattern = "global/**"
scope = "global"
[remote]
read_deny = ["global/machine/**", "inbox/**"]
write_deny = ["global/machine/**", "**/CLAUDE.md"]
[write]
guidelines = "WRITING-GUIDE.md"
inbox = "inbox/"
max_bytes = 2000
"""
FILES = {
    ".gitignore": "inbox/\n*.local.md\n",
    "WRITING-GUIDE.md": "# Writing guide\n\nWrite short pages.\n",
    "global/machine/ports.md": "# Ports\n\n## Allocated\n\n8770 is the listener.\n",
    "projects/alpha/README.md": "# Alpha\n\n## Notes\n\nalpha talks HTTP.\n\nalpha talks HTTP.\n",
    "projects/alpha/CLAUDE.md": "# Alpha agent notes\n",
    "projects/alpha/runbook.md": "# Alpha runbook\n\nrestart it\n",
}
# Not a real key: built so this file never holds a literal that looks like one.
FAKE_GH = "ghp" + "_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


@pytest.fixture
def service(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> Iterator[KbService]:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    cfg = machine_config(root)
    svc = KbService(cfg, Index.open(cfg, embedder=embedder))
    svc.reconcile()
    yield svc
    svc.close()


def journal(svc: KbService) -> list[dict[str, object]]:
    path = svc.cfg.index_dir.with_name("writes.log")
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------- edit


def test_edit_replaces_the_one_occurrence_and_is_searchable_at_once(service: KbService) -> None:
    out = service.edit(
        "global/machine/ports.md",
        "8770 is the listener.",
        "8770 is the zanzibar listener.",
        "port note",
        client="test",
    )
    text = (service.root / "global/machine/ports.md").read_text()
    assert "8770 is the zanzibar listener." in text
    assert out["path"] == "global/machine/ports.md"
    assert out["sha256"] == service.read("global/machine/ports.md")["sha256"]
    hits = service.search("zanzibar listener", k=20)["hits"]
    # re-indexed by the write: an index hit, not a grep of a pending file
    assert [h["source"] for h in hits if "zanzibar" in h["snippet"]] == ["index"]
    [entry] = journal(service)
    assert entry["tool"] == "kb_edit" and entry["listener"] == "local"
    assert entry["client"] == "test" and entry["reason"] == "port note"
    assert entry["after"] == out["sha256"] and entry["before"] != entry["after"]


def test_edit_refuses_text_that_is_not_there(service: KbService) -> None:
    with pytest.raises(WriteRefused, match="old_text occurs 0 times"):
        service.edit("global/machine/ports.md", "9999", "x", "r")


def test_edit_refuses_text_that_occurs_twice(service: KbService) -> None:
    with pytest.raises(WriteRefused, match="old_text occurs 2 times"):
        service.edit("projects/alpha/README.md", "alpha talks HTTP.", "x", "r")


def test_edit_refuses_when_the_file_changed_since_the_client_read_it(service: KbService) -> None:
    seen = service.read("global/machine/ports.md")["sha256"]
    (service.root / "global/machine/ports.md").write_text(
        "# Ports\n\n8770 is the listener.\n\nnew\n"
    )
    with pytest.raises(WriteRefused, match="changed since it was read"):
        service.edit("global/machine/ports.md", "new", "newer", "r", expected_sha256=seen)


def test_edit_refuses_a_save_that_lands_while_it_writes(
    service: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = service.root / "global/machine/ports.md"

    def editor_saves() -> None:
        target.write_text("# Ports\n\nan editor saved this\n")

    monkeypatch.setattr(write_mod, "_before_replace", editor_saves)
    with pytest.raises(WriteRefused, match="changed while writing"):
        service.edit("global/machine/ports.md", "8770 is the listener.", "x", "r")
    assert target.read_text() == "# Ports\n\nan editor saved this\n"  # the editor's save wins
    assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]


def test_edit_refuses_a_symlinked_file(service: KbService, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("secret plans\n")
    (service.root / "global/link.md").symlink_to(outside)
    with pytest.raises(PathRefused):
        service.edit("global/link.md", "secret plans", "x", "r")
    assert outside.read_text() == "secret plans\n"


def test_edit_refuses_a_path_through_a_symlinked_directory(
    service: KbService, tmp_path: Path
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "page.md").write_text("old\n")
    (service.root / "projects/beta").symlink_to(outside)
    with pytest.raises(PathRefused):
        service.edit("projects/beta/page.md", "old", "new", "r")
    with pytest.raises(PathRefused):
        service.create("projects/beta/new.md", "# New\n", "r")
    assert (outside / "page.md").read_text() == "old\n"
    assert not (outside / "new.md").exists()


@pytest.mark.parametrize(
    "path",
    ["../escape.md", "/etc/passwd.md", "global/../../x.md", ".git/config.md", "notes.txt", ""],
)
def test_create_refuses_paths_outside_markdown_in_the_kb(service: KbService, path: str) -> None:
    with pytest.raises(PathRefused):
        service.create(path, "# x\n", "r")


def test_create_refuses_a_gitignored_path(service: KbService) -> None:
    with pytest.raises(PathRefused, match="ignored"):
        service.create("global/creds.local.md", "# c\n", "r")


def test_create_writes_a_new_page_in_a_new_directory(service: KbService) -> None:
    out = service.create("projects/gamma/README.md", "# Gamma\n\nquokka facts\n", "new project")
    assert (service.root / "projects/gamma/README.md").read_text() == "# Gamma\n\nquokka facts\n"
    hits = {h["path"]: h for h in service.search("quokka facts", k=20)["hits"]}
    assert hits["projects/gamma/README.md"]["source"] == "index"
    assert journal(service)[-1]["before"] is None
    assert out["sha256"] == journal(service)[-1]["after"]


def test_create_refuses_an_existing_file(service: KbService) -> None:
    with pytest.raises(WriteRefused, match="already exists"):
        service.create("projects/alpha/README.md", "# x\n", "r")
    assert "alpha talks HTTP" in (service.root / "projects/alpha/README.md").read_text()


def test_writes_refuse_content_over_the_size_cap(service: KbService) -> None:
    with pytest.raises(WriteRefused, match="2000 bytes"):
        service.create("global/big.md", "# Big\n" + "x" * 2000, "r")


def test_writes_refuse_binary_content(service: KbService) -> None:
    with pytest.raises(WriteRefused, match="NUL"):
        service.create("global/bin.md", "# x\n\x00\x01", "r")


def test_writes_refuse_a_secret_and_never_echo_it(service: KbService) -> None:
    with pytest.raises(WriteRefused) as caught:
        service.edit("global/machine/ports.md", "8770 is the listener.", f"token {FAKE_GH}", "r")
    assert FAKE_GH not in str(caught.value)
    assert "GitHub token" in str(caught.value)
    assert not journal_exists(service)


def journal_exists(svc: KbService) -> bool:
    return svc.cfg.index_dir.with_name("writes.log").exists()


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("-----BEGIN OPENSSH PRIVATE KEY-----\nabc", "private key"),
        ("key: sk-" + "ant-api03-" + "a" * 30, "Anthropic key"),
        ("OPENAI=sk-" + "proj-" + "Ab1" * 10, "OpenAI key"),
        ("AKIA" + "ABCDEFGHIJKLMNOP", "AWS access key id"),
        ("sk_" + "live_" + "a1B2c3D4e5F6g7H8i9", "Stripe secret key"),
        ("whsec_" + "a1B2c3D4e5F6g7H8i9J0k", "Stripe webhook secret"),
        ("xox" + "b-1234567890-abcdefghij", "Slack token"),
        (
            "eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0" + ".abcdefghijkl",
            "JWT",
        ),
        ("value Zx9Qw7Er5Ty3Ui1Op0As8Df6Gh4Jk2Lz9Xc7Vb5Nm3", "high-entropy token"),
    ],
)
def test_find_secret_names_what_it_found(text: str, kind: str) -> None:
    assert find_secret(text) == kind


@pytest.mark.parametrize(
    "text",
    [
        "commit 8cb3d85f1c2a9e0b7d6c5a4f3e2d1c0b9a8f7e6d and sha256 " + "ab12" * 16,
        "The whsec_ secret printed by stripe listen goes into STRIPE_WEBHOOK_SECRET_PLATFORM",
        "uuid 123e4567-e89b-12d3-a456-426614174000; path global/machine/local-services.md",
        "sk-ant- keys live in credentials.local.md",
    ],
)
def test_find_secret_lets_ordinary_kb_text_through(text: str) -> None:
    assert find_secret(text) is None


# ---------------------------------------------------------------- remote policy


@pytest.mark.parametrize(
    ("path", "why"),
    [
        ("global/machine/ports.md", "write_deny"),
        ("projects/alpha/CLAUDE.md", "write_deny"),
        ("WRITING-GUIDE.md", "writing guide"),
    ],
)
def test_remote_writes_respect_the_write_policy(service: KbService, path: str, why: str) -> None:
    before = (service.root / path).read_text()
    with pytest.raises(PathRefused, match=why):
        service.edit(path, before.splitlines()[0], "# changed", "r", remote=True)
    assert (service.root / path).read_text() == before


def test_remote_writes_off_refuses_every_write(service: KbService) -> None:
    service.kb_cfg.remote.writes = False
    with pytest.raises(PathRefused, match="read-only"):
        service.create("projects/alpha/new.md", "# n\n", "r", remote=True)
    with pytest.raises(PathRefused, match="read-only"):
        service.note("t", "c", remote=True)


def test_local_writes_may_edit_denied_areas(service: KbService) -> None:
    service.edit("global/machine/ports.md", "8770 is the listener.", "8770: listener.", "r")
    assert journal(service)[-1]["listener"] == "local"


# ---------------------------------------------------------------- note


def test_note_writes_an_inbox_file_with_front_matter(service: KbService) -> None:
    out = service.note(
        "Port idea!",
        "Use 8772 for the next thing.",
        suggested_target="global/machine/ports.md",
        client="claude-desktop",
    )
    assert out["path"].startswith("inbox/") and out["path"].endswith("-port-idea.md")
    text = (service.root / out["path"]).read_text()
    assert text.startswith("---\nsource: llm-kb\nclient: claude-desktop\n")
    assert "suggested_target: global/machine/ports.md\n---\n\n# Port idea!\n" in text
    again = service.note("Port idea!", "second", client="x")
    assert again["path"] != out["path"]  # never overwrites a note
    assert journal(service)[-1]["tool"] == "kb_note"


def test_note_refuses_without_an_inbox(service: KbService) -> None:
    service.kb_cfg.write.inbox = None
    with pytest.raises(WriteRefused, match="no inbox"):
        service.note("t", "c")


def test_files_only_service_writes_without_an_index(
    make_kb: MakeKb, machine_config: MachineCfg
) -> None:
    root = make_kb(dict(FILES), kb_toml=KB_TOML)
    svc = KbService(machine_config(root), None)
    try:
        svc.create("global/new.md", "# New\n\nwombat\n", "r")
        assert svc.search("wombat")["hits"][0]["path"] == "global/new.md"  # grep, files only
        assert journal(svc)[-1]["path"] == "global/new.md"
    finally:
        svc.close()


def test_writes_leave_permissions_of_an_edited_file(service: KbService) -> None:
    target = service.root / "projects/alpha/runbook.md"
    os.chmod(target, 0o600)
    service.edit("projects/alpha/runbook.md", "restart it", "restart it twice", "r")
    assert target.stat().st_mode & 0o777 == 0o600


def test_uncommitted_writes_lists_only_what_git_still_shows(service: KbService) -> None:
    from conftest import git

    from llm_kb.write import uncommitted_writes

    service.create("global/kept.md", "# Kept\n", "first", client="a")
    service.create("global/done.md", "# Done\n", "second", client="b")
    service.edit("global/kept.md", "# Kept", "# Kept again", "third", client="c")
    note = service.note("An idea", "text", client="d")["path"]  # gitignored inbox
    git(service.root, "add", "global/done.md")
    git(service.root, "commit", "-q", "-m", "owner commits one")
    rows = uncommitted_writes(service.root, service.cfg.index_dir.with_name("writes.log"))
    assert [(r["path"], r["tool"], r["reason"]) for r in rows] == [
        ("global/kept.md", "kb_edit", "third"),  # latest write per path
        (note, "kb_note", "An idea"),
    ]


def test_read_waits_for_a_write_in_progress_on_that_path(service: KbService) -> None:
    import threading

    done = threading.Event()

    def read() -> None:
        service.read("projects/alpha/runbook.md")
        done.set()

    with service.syncer.lock("projects/alpha/runbook.md"):  # as kb_create holds it while writing
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        assert not done.wait(0.3)  # never a half-written page
    assert done.wait(5)


def test_create_survives_another_create_making_the_same_new_directory(
    service: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_mkdir = os.mkdir

    def racer_wins(path: str, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        real_mkdir(path, mode, dir_fd=dir_fd)  # the other create got there first
        raise FileExistsError(path)

    monkeypatch.setattr(os, "mkdir", racer_wins)
    service.create("projects/delta/README.md", "# Delta\n", "r")
    assert (service.root / "projects/delta/README.md").read_text() == "# Delta\n"


@pytest.mark.parametrize(
    "path",
    [
        "GLOBAL/machine/ports.md",
        "global/Machine/ports.md",
        "global/machine/PORTS.md",
        "Writing-Guide.md",
    ],
)
def test_remote_writes_refuse_a_case_variant_of_a_denied_path(
    service: KbService, path: str
) -> None:
    """On a case-insensitive file system the variant names the denied file, while the policy
    globs compare names exactly."""
    before = (service.root / "global/machine/ports.md").read_text()
    with pytest.raises(PathRefused):
        service.edit(path, "8770 is the listener.", "x", "r", remote=True)
    with pytest.raises(PathRefused):
        service.create(path, "# x\n", "r", remote=True)
    assert (service.root / "global/machine/ports.md").read_text() == before


def test_create_refuses_a_name_differing_only_in_case_from_an_existing_one(
    service: KbService,
) -> None:
    with pytest.raises(PathRefused, match="differs only in case"):
        service.create("Projects/alpha/new.md", "# x\n", "r")


def test_read_refuses_a_case_variant(service: KbService) -> None:
    with pytest.raises(PathRefused):
        service.read("GLOBAL/machine/ports.md")


# ---------------------------------------------------------------- delete (notes only)

NOTES_TOML = KB_TOML.replace('inbox = "inbox/"', 'inbox = "notes/"')
NOTE = "---\nsource: llm-kb\n---\n\n# Phone test\n\nwritten from the zanzibar phone\n"


@pytest.fixture
def notes_service(
    make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder
) -> Iterator[KbService]:
    files = dict(FILES) | {
        "notes/README.md": "# Notes\n",
        "notes/2026-12-06-phone-test.md": NOTE,
    }
    root = make_kb(files, kb_toml=NOTES_TOML)
    cfg = machine_config(root)
    svc = KbService(cfg, Index.open(cfg, embedder=embedder))
    svc.reconcile()
    yield svc
    svc.close()


def trash(svc: KbService) -> list[Path]:
    return sorted(trash_path(svc.cfg).iterdir())


def test_delete_moves_a_note_to_the_trash_and_out_of_search(notes_service: KbService) -> None:
    rel = "notes/2026-12-06-phone-test.md"
    assert any(h["path"] == rel for h in notes_service.search("zanzibar phone", k=20)["hits"])
    out = notes_service.delete(rel, "test note", client="test")
    assert not (notes_service.root / rel).exists()
    [kept] = trash(notes_service)
    assert kept.read_text() == NOTE  # recoverable whether or not git has it
    assert kept.name.endswith("notes__2026-12-06-phone-test.md")
    assert oct(kept.stat().st_mode & 0o777) == "0o600"
    assert out["path"] == rel
    assert out["trash"] == str(kept)
    assert not any(h["path"] == rel for h in notes_service.search("zanzibar phone", k=20)["hits"])
    entry = journal(notes_service)[-1]
    assert (entry["tool"], entry["path"], entry["listener"]) == ("kb_delete", rel, "local")
    assert entry["before"] == sha256_hex(NOTE.encode()) and entry["after"] is None


def test_delete_shows_in_uncommitted_writes(notes_service: KbService) -> None:
    rel = "notes/2026-12-06-phone-test.md"
    notes_service.delete(rel, "test note")
    pending = write_mod.uncommitted_writes(notes_service.root, notes_service.writer.journal)
    assert [(e["tool"], e["path"]) for e in pending] == [("kb_delete", rel)]


@pytest.mark.parametrize(
    ("rel", "why"),
    [
        ("projects/alpha/runbook.md", "only notes"),
        ("notes/README.md", "only notes"),
        ("notes/missing.md", "not a file"),
        ("NOTES/2026-12-06-phone-test.md", "only notes"),
    ],
)
def test_delete_refuses_anything_but_a_note(notes_service: KbService, rel: str, why: str) -> None:
    with pytest.raises(PathRefused, match=why):
        notes_service.delete(rel, "nope")
    assert (notes_service.root / "projects/alpha/runbook.md").exists()
    assert (notes_service.root / "notes/2026-12-06-phone-test.md").exists()
    assert not trash_path(notes_service.cfg).exists()


def test_delete_remote_follows_the_remote_write_rules(notes_service: KbService) -> None:
    rel = "notes/2026-12-06-phone-test.md"
    notes_service.kb_cfg = notes_service.kb_cfg.model_copy(
        update={"remote": notes_service.kb_cfg.remote.model_copy(update={"writes": False})}
    )
    with pytest.raises(PathRefused, match="read-only for remote"):
        notes_service.delete(rel, "nope", remote=True)
    assert (notes_service.root / rel).exists()
    notes_service.kb_cfg = notes_service.kb_cfg.model_copy(
        update={"remote": notes_service.kb_cfg.remote.model_copy(update={"writes": True})}
    )
    notes_service.delete(rel, "phone", remote=True)
    assert not (notes_service.root / rel).exists()
    assert journal(notes_service)[-1]["listener"] == "remote"


def test_delete_refuses_a_note_an_editor_saved_meanwhile(
    notes_service: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    rel = "notes/2026-12-06-phone-test.md"
    newer = NOTE + "\na line the owner just typed\n"

    def editor_saves() -> None:
        (notes_service.root / rel).write_text(newer)

    monkeypatch.setattr(write_mod, "_before_replace", editor_saves)
    with pytest.raises(WriteRefused, match="changed while"):
        notes_service.delete(rel, "test note")
    assert (notes_service.root / rel).read_text() == newer  # nothing the owner typed is lost
    assert not [e for e in journal_or_empty(notes_service) if e["tool"] == "kb_delete"]


def journal_or_empty(svc: KbService) -> list[dict[str, object]]:
    path = svc.cfg.index_dir.with_name("writes.log")
    return journal(svc) if path.exists() else []
