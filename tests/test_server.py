import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from imgsearch.embedder import FakeEmbedder, GpuUnavailable
from imgsearch.server import Backend, create_app

TOKEN = "t0k"
H = {"x-token": TOKEN}


def make_client(factory, cache_dir, load=True):
    backend = Backend(factory, cache_dir)
    if load:
        backend.load_embedder()
    app = create_app(backend, TOKEN)
    return backend, TestClient(app, base_url="http://127.0.0.1")


def wait_done(client, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get("/status", headers=H).json()
        if not s["indexing_active"] and s["indexing"] and s["indexing"]["phase"] in ("done", "error", "cancelled"):
            return s
        time.sleep(0.1)
    raise AssertionError("indexing did not finish")


@pytest.fixture
def api(library, cache_dir):
    backend, client = make_client(FakeEmbedder, cache_dir)
    r = client.post("/index", json={"path": str(library)}, headers=H)
    assert r.status_code == 202, r.text
    status = wait_done(client)
    assert status["indexing"]["phase"] == "done", status["indexing"]["message"]
    return backend, client, library


def test_auth_and_host_checks(cache_dir):
    _, client = make_client(FakeEmbedder, cache_dir)
    assert client.get("/health").json() == {"ok": True}
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"x-token": "wrong"}).status_code == 401
    assert client.get("/status", headers=H).status_code == 200
    # DNS-rebinding style request with a foreign Host header is rejected
    evil = TestClient(client.app, base_url="http://evil.example")
    assert evil.get("/health").status_code == 400


def test_status_reports_diagnostics(api):
    _, client, library = api
    s = client.get("/status", headers=H).json()
    assert s["embedder"]["state"] == "ready"
    assert s["embedder"]["diagnostics"]["self_test"]["ok"] is True
    assert s["library"]["images"] == 7 and s["library"]["root"] == str(library.resolve())
    assert s["indexing"]["phase"] == "done"


def test_search_endpoint(api):
    _, client, _ = api
    r = client.post("/search", json={"query": "red", "k": 3}, headers=H).json()
    names = {h["rel_path"].rsplit("/", 1)[-1] for h in r["hits"]}
    assert names == {"a_red1.jpg", "a_red2.jpg", "d_red3.png"}
    assert r["searched"] == 7 and r["took_ms"] >= 0

    r = client.post("/search", json={"query": "red", "camera": "canon", "k": 10}, headers=H).json()
    assert len(r["hits"]) == 2

    first = r["hits"][0]["id"]
    like = client.post("/search", json={"like_id": first, "k": 3}, headers=H).json()
    assert first not in [h["id"] for h in like["hits"]]


def test_search_validation(api):
    _, client, _ = api
    assert client.post("/search", json={}, headers=H).status_code == 422
    assert client.post("/search", json={"query": "a", "like_id": 1}, headers=H).status_code == 422
    assert client.post("/search", json={"query": "   "}, headers=H).status_code == 422
    assert client.post("/search", json={"like_id": 99999}, headers=H).status_code == 404
    assert client.post("/search", json={"query": "x", "k": 0}, headers=H).status_code == 422


def test_thumb_image_and_info(api):
    _, client, library = api
    hit = client.post("/search", json={"query": "blue", "k": 1}, headers=H).json()["hits"][0]
    i = hit["id"]
    assert client.get(f"/thumb/{i}").status_code == 401                     # no token
    r = client.get(f"/thumb/{i}", params={"token": TOKEN})                    # token in URL for image views
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    r = client.get(f"/image/{i}", headers=H)
    assert r.status_code == 200 and r.content == (library / hit["rel_path"]).read_bytes()
    info = client.get(f"/info/{i}", headers=H).json()
    assert info["abs_path"].endswith(hit["rel_path"]) and info["exists"] is True
    assert client.get("/thumb/424242", headers=H).status_code == 404


def test_untrusted_index_cannot_escape_folder(api, tmp_path):
    backend, client, library = api
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"top secret")
    db_path = library / ".imgsearch" / "index.sqlite"
    con = sqlite3.connect(db_path)
    con.execute("UPDATE images SET rel_path=? WHERE id=1", ("../secret.jpg",))
    con.execute("UPDATE images SET rel_path=? WHERE id=2", (str(secret),))
    con.execute("UPDATE images SET rel_path=? WHERE id=3", ("trip/../../secret.jpg",))
    con.execute("UPDATE images SET rel_path=? WHERE id=4", ("notes.txt",))
    con.commit()
    con.close()
    for i in (1, 2, 3, 4):
        assert client.get(f"/image/{i}", headers=H).status_code == 400, i


def test_missing_file_gives_404_not_crash(api):
    _, client, library = api
    hit = client.post("/search", json={"query": "red", "k": 1}, headers=H).json()["hits"][0]
    (library / hit["rel_path"]).unlink()
    assert client.get(f"/image/{hit['id']}", headers=H).status_code == 404
    assert client.get(f"/info/{hit['id']}", headers=H).json()["exists"] is False


def test_gpu_failure_is_reported_loudly_not_silently(cache_dir, library):
    def broken():
        raise GpuUnavailable("PyTorch reports the MPS GPU as unavailable. Refusing to fall back to the CPU.")

    _, client = make_client(broken, cache_dir)
    s = client.get("/status", headers=H).json()
    assert s["embedder"]["state"] == "error"
    assert "Refusing to fall back to the CPU" in s["embedder"]["error"]
    r = client.post("/index", json={"path": str(library)}, headers=H)
    assert r.status_code == 503 and "Refusing to fall back" in r.json()["detail"]
    assert client.post("/search", json={"query": "x"}, headers=H).status_code == 503


def test_model_loading_state(cache_dir, library):
    _, client = make_client(FakeEmbedder, cache_dir, load=False)
    assert client.get("/status", headers=H).json()["embedder"]["state"] == "loading"
    assert client.post("/index", json={"path": str(library)}, headers=H).status_code == 503


def test_model_mismatch_requires_reset(api, cache_dir):
    _, _, library = api

    class OtherModel(FakeEmbedder):
        name = "another-model"

    _, client2 = make_client(OtherModel, cache_dir)
    r = client2.post("/library/open", json={"path": str(library)}, headers=H)
    assert r.status_code == 409 and "reset" in r.json()["detail"].lower()

    # without reset, indexing refuses too; the old index is left untouched
    assert client2.post("/index", json={"path": str(library)}, headers=H).status_code == 409

    # explicit reset: rebuilds the whole index with the new model
    r = client2.post("/index", json={"path": str(library), "reset": True}, headers=H)
    assert r.status_code == 202
    s = wait_done(client2)
    assert s["indexing"]["phase"] == "done" and s["library"]["images"] == 7
    r = client2.post("/search", json={"query": "red", "k": 3}, headers=H)
    assert r.status_code == 200 and len(r.json()["hits"]) == 3
    # and the library now belongs to the new model
    _, client3 = make_client(OtherModel, cache_dir)
    assert client3.post("/library/open", json={"path": str(library)}, headers=H).status_code == 200


def test_open_existing_index_without_reindexing(api, cache_dir):
    _, _, library = api
    _, client2 = make_client(FakeEmbedder, cache_dir)
    s = client2.post("/library/open", json={"path": str(library)}, headers=H).json()
    assert s["library"]["images"] == 7 and s["library"]["loaded_for_search"] == 7
    assert len(client2.post("/search", json={"query": "green", "k": 2}, headers=H).json()["hits"]) == 2


def test_bad_folder(cache_dir):
    _, client = make_client(FakeEmbedder, cache_dir)
    r = client.post("/index", json={"path": "/definitely/not/mounted"}, headers=H)
    assert r.status_code == 404 and "mounted" in r.json()["detail"]
    assert client.post("/search", json={"query": "x"}, headers=H).status_code == 409   # no folder open


def test_errors_endpoint(library, cache_dir):
    (library / "city/bad.jpg").write_bytes(b"nope")
    _, client = make_client(FakeEmbedder, cache_dir)
    client.post("/index", json={"path": str(library)}, headers=H)
    wait_done(client)
    errs = client.get("/errors", headers=H).json()["errors"]
    assert [e["rel_path"] for e in errs] == ["city/bad.jpg"]


def test_status_during_final_commit(api, monkeypatch):
    backend, _, _ = api
    running = True

    def count_before_commit():
        nonlocal running
        running = False
        return 4

    monkeypatch.setattr(backend, "indexing_active", lambda: running)
    monkeypatch.setattr(backend.db, "count", count_before_commit)
    snapshot = backend.status()
    assert snapshot["library"]["images"] == 4
    assert snapshot["indexing_active"]
