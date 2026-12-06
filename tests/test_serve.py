import json
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from conftest import DownEmbedder, MakeKb, running, wait_until
from fastmcp import Client

from llm_kb.auth import local_url, proof
from llm_kb.config import MachineConfig
from llm_kb.index import Index
from llm_kb.serve import build_app, run_serve, start_workers, uvicorn_config
from llm_kb.service import KbService

MachineCfg = Callable[..., MachineConfig]
TOKEN = "t" * 64
AUTH = {"Authorization": f"Bearer {TOKEN}"}
FILES = {"global/ports.md": "# Machine\n\n## Ports\n\nThe local listener uses 8770.\n"}


@pytest.fixture
def service(make_kb: MakeKb, machine_config: MachineCfg, embedder: DownEmbedder) -> KbService:
    root = make_kb(dict(FILES))
    cfg = machine_config(root)
    svc = KbService(cfg, Index.open(cfg, embedder=embedder))
    svc.reconcile()
    return svc


def test_listener_rejects_origin_and_foreign_host(service: KbService) -> None:
    with running(build_app(service, token=TOKEN)) as url:
        evil_origin = httpx.post(f"{url}/mcp", headers={"Origin": "https://evil.example"})
        assert evil_origin.status_code == 403
        local_origin = httpx.get(f"{url}/health", headers={"Origin": "http://127.0.0.1"})
        assert local_origin.status_code == 403  # any Origin: browsers never talk to the listener
        evil_host = httpx.get(f"{url}/health", headers={"Host": "evil.example:8770"})
        assert evil_host.status_code == 403
        health = httpx.get(f"{url}/health", headers={"Host": "localhost:8770"})
        assert health.status_code == 200
        assert health.json() == {"ok": True, "pending": 0, "embedder": "reachable"}


@pytest.mark.anyio
async def test_serve_answers_kb_search_over_http(service: KbService) -> None:
    with running(build_app(service, token=TOKEN)) as url:
        async with Client(f"{url}/mcp", auth=TOKEN) as client:
            result = await client.call_tool("kb_search", {"query": "listener 8770"})
    assert result.data["hits"][0]["path"] == "global/ports.md"


def test_status_route_with_verify(service: KbService) -> None:
    with running(build_app(service, token=TOKEN)) as url:
        plain = httpx.get(f"{url}/status", headers=AUTH).json()
        checked = httpx.get(f"{url}/status", params={"verify": "1"}, headers=AUTH).json()
    assert plain["indexed"] == 1 and "verify" not in plain
    assert checked["verify"]["ok"] is True


def test_serve_refuses_when_index_busy(
    make_kb: MakeKb,
    machine_config: MachineCfg,
    embedder: DownEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = make_kb(dict(FILES))
    cfg = machine_config(root)
    held = Index.open(cfg, embedder=embedder)
    try:
        assert run_serve(cfg) == 2
        assert "in use" in capsys.readouterr().err
    finally:
        held.close()


def test_serve_binds_loopback_only(service: KbService, tmp_path: Path) -> None:
    config = uvicorn_config(build_app(service, token=TOKEN), service.cfg)
    assert (config.host, config.port) == ("127.0.0.1", 8770)
    assert local_url(service.cfg) == "http://127.0.0.1:8770"


def test_serve_workers_reconcile_and_watch(service: KbService) -> None:
    (service.root / "early.md").write_text("# Early\n\nwritten before serve started\n")
    stop = start_workers(service)
    try:
        assert wait_until(lambda: service.state.get("early.md") is not None)  # start reconcile
        time.sleep(0.3)
        (service.root / "late.md").write_text("# Late\n\nwritten while serve runs\n")
        assert wait_until(lambda: service.state.get("late.md") is not None, timeout=8)  # watcher
    finally:
        stop()


def test_slow_status_does_not_block_other_requests(
    service: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    real_status = service.status

    def slow_status(verify: bool = False) -> dict[str, object]:
        if verify:
            time.sleep(1.5)  # a verify scan of a large KB, or a hung embedder
        return real_status(verify=False)

    monkeypatch.setattr(service, "status", slow_status)
    with running(build_app(service, token=TOKEN)) as url:
        slow = threading.Thread(
            target=httpx.get,
            args=(f"{url}/status",),
            kwargs={"params": {"verify": "1"}, "headers": AUTH, "timeout": 10},
        )
        slow.start()
        time.sleep(0.2)
        started = time.monotonic()
        assert httpx.get(f"{url}/health", timeout=10).status_code == 200
        assert time.monotonic() - started < 1.0
        slow.join()


def test_reconcile_loop_survives_unexpected_error(
    service: KbService, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    from llm_kb import serve

    calls: list[int] = []

    def flaky(stop: object = None) -> object:
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return None

    monkeypatch.setattr(serve, "RECONCILE_S", 0.05)
    monkeypatch.setattr(service, "reconcile", flaky)
    stop = start_workers(service)
    try:
        assert wait_until(lambda: len(calls) >= 2, timeout=3)
    finally:
        stop()


def test_stopping_workers_interrupts_a_long_reconcile(
    make_kb: MakeKb, machine_config: MachineCfg
) -> None:
    class Slow(DownEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            time.sleep(0.3)
            return super().embed_documents(texts)

    root = make_kb({f"d{i}.md": f"# D{i}\n\ndoc {i}\n" for i in range(30)})
    cfg = machine_config(root)
    svc = KbService(cfg, Index.open(cfg, embedder=Slow()))
    stop = start_workers(svc)
    time.sleep(0.5)  # reconcile is a few files in, ~9 s of embedding left
    started = time.monotonic()
    stop()
    assert time.monotonic() - started < 3  # launchd kills after 20 s; a first index takes minutes
    svc.close()


def test_mcp_and_status_require_the_token(service: KbService) -> None:
    with running(build_app(service, token=TOKEN)) as url:
        assert httpx.post(f"{url}/mcp").status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert httpx.post(f"{url}/mcp", headers=wrong).status_code == 401
        assert httpx.get(f"{url}/status").status_code == 401
        assert httpx.get(f"{url}/status", headers=AUTH).status_code == 200
        assert httpx.get(f"{url}/health").status_code == 200  # liveness stays open
        nonce = "ab" * 16
        answer = httpx.get(f"{url}/auth", params={"nonce": nonce}).json()
        assert answer == {"proof": proof(TOKEN, nonce)}
        assert httpx.get(f"{url}/auth", params={"nonce": "x"}).status_code == 400


def test_search_route_is_kb_search_without_a_session(service: KbService) -> None:
    # the per-prompt hook's way in (§12): the same result as kb_search, behind the same token
    with running(build_app(service, token=TOKEN)) as url:
        body = {"query": "listener 8770", "k": 2, "cwd": "/nowhere"}
        got = httpx.post(f"{url}/search", json=body, headers=AUTH)
        assert got.status_code == 200
        direct = service.search("listener 8770", k=2, cwd="/nowhere")
        assert got.json() == json.loads(json.dumps(direct))
        assert got.json()["hits"][0]["path"] == "global/ports.md"
        assert httpx.post(f"{url}/search", json=body).status_code == 401
        empty = httpx.post(f"{url}/search", json={"query": " "}, headers=AUTH)
        assert empty.status_code == 400 and "empty" in empty.json()["error"]
