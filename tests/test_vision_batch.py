import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from imgsearch import vision, vision_batch as batch, vision_review


@pytest.fixture
def opts(tmp_path, monkeypatch):
    root = tmp_path / "photos"
    root.mkdir()
    Image.new("RGB", (36, 48), "red").save(root / "first.jpg")
    monkeypatch.setattr(vision, "ask", lambda *a: answer())
    return SimpleNamespace(folder=root, database=tmp_path / "db.sqlite", model="local",
                           url=vision.DEFAULT_URL, reasoning="auto", revision="", limit=None,
                           allow_sleep=True, run=1, output=tmp_path / "review.html",
                           operation="review", failed_only=False)


def answer():
    return json.dumps(dict(caption="<script>hi</script>", caption_zh="红色", subjects=[],
                           relationships=[], photography=[], uncertain=[], keywords=["red", "红色"]))


def test_scan_cache_and_review(opts):
    root = opts.folder
    sub = root / "sub"
    sub.mkdir()
    (sub / "copy.jpg").write_bytes((root / "first.jpg").read_bytes())
    (sub / "broken.rw2").write_bytes(b"invalid")
    (sub / "link.jpg").symlink_to(root / "first.jpg")
    (sub / "loop").symlink_to(root)
    assert len(batch.discover(root, 1)) == 1
    first = batch.index(None, opts)
    assert (first["ok"], first["failed"], first["cached"]) == (1, 1, 1)
    assert batch.index(None, opts)["cached"] == 2
    opts.debug = True
    assert vision_review.review(opts) == 0
    html = opts.output.read_text()
    assert "红色" in html and "broken.rw2" in html and "data:image/jpeg" in html
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert vision_review.review(opts) == 1
    opts.revision = "v2"
    assert batch.index(None, opts)["ok"] == 1
    Image.new("RGB", (36, 48), "blue").save(root / "first.jpg")
    assert batch.index(None, opts)["ok"] == 1


def test_interrupt_resume(opts, monkeypatch):
    Image.new("RGB", (36, 48), "white").save(opts.folder / "second.png")
    calls = []

    def ask(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return answer()

    monkeypatch.setattr(vision, "ask", ask)
    with pytest.raises(KeyboardInterrupt):
        batch.index(None, opts)
    with sqlite3.connect(opts.database) as db:
        assert db.execute("select state from vision_runs").fetchone()[0] == "paused"
    assert batch.index(None, opts)["cached"] == 1
    assert len(calls) == 3


def test_outage(opts, monkeypatch):
    waits = []
    monkeypatch.setattr(batch.time, "sleep", waits.append)

    def disconnected(*args):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(vision, "ask", disconnected)
    with pytest.raises(httpx.ConnectError):
        batch.index(None, opts)
    assert waits == [5, 20]
    with sqlite3.connect(opts.database) as db:
        assert db.execute("select count(*) from vision_results").fetchone()[0] == 0
        assert db.execute("select state from vision_runs").fetchone()[0] == "paused"


def test_changed_during_inference(opts, monkeypatch):
    def changed(*args):
        (opts.folder / "first.jpg").write_bytes(b"replaced")
        return answer()

    monkeypatch.setattr(vision, "ask", changed)
    assert batch.index(None, opts)["failed"] == 1


@pytest.fixture
def publication(opts, monkeypatch):
    from imgsearch import publication as pub
    from imgsearch.finder_tags import MemoryXattr
    monkeypatch.setattr(pub, "spotlight", lambda path: [])
    batch.index(None, opts)
    db = sqlite3.connect(opts.database)
    yield pub, db, MemoryXattr(), str(opts.folder / "first.jpg")
    db.close()


@pytest.mark.parametrize("original", [None, ["Red", "personal"]])
def test_keyword_roundtrip(publication, original):
    pub, db, attrs, name = publication
    raw = pub.plistlib.dumps(original) if original else None
    if raw:
        attrs.set(name, pub.FIELD, raw)
    plan = pub.preview(db, attrs, 1)["plan"]
    assert attrs.get(name, pub.FIELD) == raw
    assert not pub.execute(db, attrs, plan, "apply")["conflicts"]
    count = attrs.writes
    assert pub.decode(attrs.get(name, pub.FIELD)) == (original or ["red"]) + ["红色"]
    pub.execute(db, attrs, plan, "apply")
    assert attrs.writes == count
    pub.execute(db, attrs, plan, "undo")
    assert attrs.get(name, pub.FIELD) == raw


def test_preserve_edits(publication):
    pub, db, attrs, name = publication
    plan = pub.preview(db, attrs, 1)["plan"]
    pub.execute(db, attrs, plan, "apply")
    attrs.set(name, pub.FIELD, b"manual edit")
    assert pub.execute(db, attrs, plan, "undo")["conflicts"]
    assert attrs.get(name, pub.FIELD) == b"manual edit"
    assert pub.preview(db, attrs, 1)["skipped"]


def test_replaced_source(publication, opts):
    pub, db, attrs, name = publication
    plan = pub.preview(db, attrs, 1)["plan"]
    path = opts.folder / "first.jpg"
    saved = path.rename(opts.folder / "moved.jpg")
    path.write_bytes(saved.read_bytes())
    assert pub.execute(db, attrs, plan, "apply")["conflicts"]
    assert not attrs.writes


def test_recover_after_write(publication, monkeypatch):
    pub, db, attrs, name = publication
    plan = pub.preview(db, attrs, 1)["plan"]
    actual = attrs.set

    def interrupted(*args):
        actual(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(attrs, "set", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pub.execute(db, attrs, plan, "apply")
    assert pub.execute(db, attrs, plan, "verify")["results"][0]["state"] == "applied"
    pub.execute(db, attrs, plan, "undo")
    assert attrs.get(name, pub.FIELD) is None


def test_embedded_keywords(publication, monkeypatch):
    pub, db, attrs, name = publication
    monkeypatch.setattr(pub, "spotlight", lambda path: ["unseen"])
    assert pub.preview(db, attrs, 1)["skipped"]
    assert not attrs.writes


def test_compact_is_separate_and_retries_memory_guard(opts, monkeypatch):
    assert batch.index(None, opts)["ok"] == 1
    opts.compact = True
    waits = []
    monkeypatch.setattr(batch.time, "sleep", waits.append)
    def retry(client, model, prompt, image, limit, reasoning):
        assert prompt == vision.COMPACT_PROMPT and limit == 320
        if not waits:
            httpx.Response(400, request=httpx.Request("POST", "http://localhost"),
                           json={"error": {"omlx_code": "prefill_memory_exceeded"}}).raise_for_status()
        return answer()
    monkeypatch.setattr(vision, "ask", retry)
    assert batch.index(None, opts)["ok"] == 1
    assert waits == [25]
    assert batch.index(None, opts)["cached"] == 1


def test_compact_rejects_single_language(opts, monkeypatch):
    opts.compact = True
    monkeypatch.setattr(vision, "ask", lambda *a: json.dumps(dict(json.loads(answer()), keywords=["red", "sky"])))
    assert batch.index(None, opts)["failed"] == 1


def test_parallel_cache_and_folder_labels(opts, monkeypatch):
    from threading import Barrier
    barrier = Barrier(2, timeout=5)
    calls = []

    def concurrent(*a):
        calls.append(1)
        barrier.wait()
        return answer()

    opts.concurrency = 2
    sub = opts.folder / "云南 2018:19" / "DJI"
    sub.mkdir(parents=True)
    (sub / "duplicate.jpg").write_bytes((opts.folder / "first.jpg").read_bytes())
    Image.new("RGB", (32, 24), "blue").save(sub / "other.png")
    monkeypatch.setattr(vision, "ask", concurrent)
    report = batch.index(None, opts)
    assert len(calls) == report["ok"] == 2 and report["cached"] == 1
    with sqlite3.connect(opts.database) as db:
        found = list(vision_review.search(db, report["run"], "yunnan"))
        assert [row["number"] for row in found] == [2, 3]
        assert all("大疆" in row["terms"]["folder"] for row in found)
    opts.concurrency = 1
    assert batch.index(None, opts)["cached"] == 3


def test_parallel_memory_backoff(opts, monkeypatch):
    from threading import Barrier, Lock
    barrier = Barrier(2, timeout=5)
    lock = Lock()
    calls = []
    opts.concurrency = 2
    Image.new("RGB", (20, 30), "blue").save(opts.folder / "b.jpg")

    def request(*a):
        with lock:
            calls.append(1)
            position = len(calls)
        if position <= 2:
            barrier.wait()
        if position == 1:
            httpx.Response(400, request=httpx.Request("POST", "http://localhost"),
                           json={"error": {"omlx_code": "prefill_memory_exceeded"}}).raise_for_status()
        return answer()

    monkeypatch.setattr(vision, "ask", request)
    assert batch.index(None, opts)["ok"] == 2
    assert len(calls) == 3


def test_preview_sources_are_opt_in(publication):
    pub, db, attrs, name = publication
    terms = ["term" + str(i) for i in range(20)]
    obs = dict(json.loads(answer()), keywords=terms, related=["loose"])
    db.execute("UPDATE vision_results SET observation=?", (json.dumps(obs),))
    assert pub.preview(db, attrs, 1)["changes"][0]["add"] == terms
    assert pub.preview(db, attrs, 1, include_related=True)["changes"][0]["add"] == terms + ["loose"]
    assert attrs.writes == 0


def test_ancestor_context_with_cached_image(opts):
    root = opts.folder
    opts.folder = root / "01-Chicago&Evanston" / "Downtown Chicago"
    opts.folder.mkdir(parents=True)
    (root / "first.jpg").rename(opts.folder / "a.jpg")
    batch.index(None, opts)
    opts.context_root = root
    report = batch.index(None, opts)
    assert report["cached"] == 1
    with sqlite3.connect(opts.database) as db:
        found = list(vision_review.search(db, report["run"], "芝加哥市中心"))
        assert found[0]["matched"] == ["folder"]
        assert "01-Chicago&Evanston" in found[0]["terms"]["folder"]
    opts.context_root = opts.folder / "nonexistent"
    with pytest.raises(OSError):
        batch.index(None, opts)


def test_eight_simultaneous_requests(opts, monkeypatch):
    from threading import Barrier
    gate = Barrier(8, timeout=10)
    opts.concurrency = 8
    for i in range(7):
        Image.new("RGB", (32, 32), (i * 30, 50, 100)).save(opts.folder / f"{i}.png")

    def recognize(*a):
        gate.wait()
        return answer()

    monkeypatch.setattr(vision, "ask", recognize)
    assert batch.index(None, opts)["ok"] == 8


def test_review_modes(opts):
    from imgsearch.cli import main
    for name in ("uncertain", "check"):
        Image.new("RGB", (36, 48), "blue" if name == "check" else "green").save(opts.folder / (name + ".jpg"))
    (opts.folder / "broken.jpg").write_bytes(b"broken")
    batch.index(None, opts)
    with sqlite3.connect(opts.database) as db:
        db.execute("""UPDATE vision_results SET observation=? WHERE cache_key IN
            (SELECT cache_key FROM vision_items WHERE relative='uncertain.jpg')""",
                   (json.dumps(dict(json.loads(answer()), uncertain=["species"])),))
        db.execute("""UPDATE vision_results SET attempts=2 WHERE cache_key IN
            (SELECT cache_key FROM vision_items WHERE relative='check.jpg')""")
    for flag, count in [([], 3), (["--debug"], 4), (["--failed-only"], 1)]:
        out = opts.folder.parent / f"report{count}.html"
        assert main(["vision", "review", "--run", "1", "--database", str(opts.database),
                     "--output", str(out), *flag]) == 0
        html = out.read_text()
        assert html.count("<section>") == count
        assert ("first.jpg" in html) == (count == 4)
        if count > 1:
            assert html.index("broken.jpg") < html.index("check.jpg") < html.index("uncertain.jpg")
            assert "validation retry" in html and "species" in html
    with pytest.raises(SystemExit):
        main(["vision", "review", "--run", "1", "--output", "unused.html", "--debug", "--failed-only"])


def test_review_accuracy_signals(opts):
    item = dict(state="ok", attempts=1, error=None)
    obs = json.loads(answer())
    assert not vision_review.warnings(item, obs)
    assert vision_review.warnings(item, dict(obs, caption="Possibly a park"))
    assert vision_review.warnings(item, dict(obs, caption_zh="疑似公园"))
    assert vision_review.warnings(item, dict(obs, keywords=["red"]))
    assert vision_review.warnings(item, dict(obs, keywords=["red", "blue", "红色"]))
    assert vision_review.warnings(item, dict(obs, related=["color"]))
    assert not vision_review.warnings(item, dict(obs, keywords=["red 红色"]))
    assert not vision_review.warnings(item, dict(obs, keywords=["red", "blue", "红色", "蓝色"]))
    assert vision_review.warnings(item, dict(obs, caption_zh=""))


def test_clear_nested_runs_and_shared_cache(opts):
    from imgsearch.vision_clear import clear
    root = opts.folder
    sub = root / "trip"
    nested = sub / "day"
    nested.mkdir(parents=True)
    sibling = root / "trip2"
    sibling.mkdir()
    (nested / "copy.jpg").write_bytes((root / "first.jpg").read_bytes())
    Image.new("RGB", (36, 48), "green").save(sibling / "other.jpg")
    Image.new("RGB", (36, 48), "blue").save(sub / "unique.jpg")
    (sub / "bad.jpg").write_bytes(b"bad")
    batch.index(None, opts)
    preview = clear(opts.database, sub)
    assert preview["preview"] and preview["records"] == 3
    opts.folder = sub
    assert batch.index(None, opts)["cached"] == 2
    with pytest.raises(ValueError):
        clear(opts.database, sub, preview["confirm"])
    preview = clear(opts.database, sub)
    assert preview["records"] == 6 and preview["photos"] == 3
    assert preview["shared_entries_kept"] == preview["cache_entries_to_remove"] == 1
    assert not clear(opts.database, sub, preview["confirm"])["preview"]
    assert clear(opts.database, sub)["records"] == 0
    with sqlite3.connect(opts.database) as db:
        assert db.execute("SELECT state FROM vision_runs ORDER BY id").fetchall() == [
            ("trimmed",), ("cleared",)]
        assert db.execute("SELECT relative FROM vision_items ORDER BY number").fetchall() == [
            ("first.jpg",), ("trip2/other.jpg",)]
        assert db.execute("SELECT count(*) FROM vision_results").fetchone()[0] == 2
    result = batch.index(None, opts)
    assert (result["ok"], result["cached"], result["failed"]) == (1, 1, 1)


def test_clear_preserves_undo(publication, opts):
    from imgsearch.vision_clear import clear
    pub, db, attrs, name = publication
    plan = pub.preview(db, attrs, 1)["plan"]
    pub.execute(db, attrs, plan, "apply")
    before = attrs.get(name, pub.FIELD)
    assert before
    token = clear(opts.database, opts.folder)["confirm"]
    clear(opts.database, opts.folder, token)
    assert attrs.get(name, pub.FIELD) == before
    pub.execute(db, attrs, plan, "undo")
    assert attrs.get(name, pub.FIELD) is None


def test_clear_blocks_active_run(opts):
    from imgsearch.vision_clear import clear
    batch.index(None, opts)
    token = clear(opts.database, opts.folder)["confirm"]
    with sqlite3.connect(opts.database) as db:
        db.execute("UPDATE vision_runs SET state='running'")
    with pytest.raises(ValueError, match="running"):
        clear(opts.database, opts.folder, token)


def test_cli_cached_run_never_opens_server(opts, monkeypatch, capsys):
    from imgsearch.cli import main
    batch.index(None, opts)
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("Unexpected server connection"))
    assert main(["vision", "index", str(opts.folder), "--database", str(opts.database),
                 "--model", opts.model, "--url", opts.url, "--key-file", "missing.env",
                 "--concurrency", "8", "--allow-sleep"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["cached"] == 1 and result["ok"] == 0 and result["color_check"] == "skipped"


def test_parallel_outage_saves_successful_sibling(opts, monkeypatch):
    from threading import Event
    opts.concurrency = 2
    Image.new("RGB", (20, 30), "blue").save(opts.folder / "second.jpg")
    original = batch.recognize
    failed = Event()

    def worker(client, args, path, sha, parallel):
        if path.name == "first.jpg":
            failed.set()
            raise httpx.ConnectError("offline")
        assert failed.wait(5)
        return original(client, args, path, sha, parallel)

    with monkeypatch.context() as patch:
        patch.setattr(batch, "recognize", worker)
        with pytest.raises(httpx.ConnectError):
            batch.index(None, opts)
    with sqlite3.connect(opts.database) as db:
        assert db.execute("SELECT state FROM vision_runs").fetchone() == ("paused",)
        assert db.execute("SELECT relative FROM vision_items").fetchall() == [("second.jpg",)]
    result = batch.index(None, opts)
    assert result["cached"] == result["ok"] == 1


def test_mixed_cache_connects_once(opts):
    batch.index(None, opts)
    for color in ("blue", "green"):
        Image.new("RGB", (20, 30), color).save(opts.folder / f"{color}.jpg")
    opts.concurrency = 2
    calls = []
    result = batch.index(None, opts, connect=lambda: calls.append(True))
    assert calls == [True]
    assert result["cached"] == 1 and result["ok"] == 2


def test_misplaced_image_search_and_prompt(opts, monkeypatch):
    calls = []

    def ask(client, model, prompt, image, *rest):
        calls.append((prompt, image))
        return json.dumps(dict(json.loads(answer()), related=["lake"]))

    monkeypatch.setattr(vision, "ask", ask)
    first = opts.folder / "first.jpg"
    for folder in ("Chicago River", "Shenyang"):
        (opts.folder / folder).mkdir()
        (opts.folder / folder / "copy.jpg").write_bytes(first.read_bytes())
    first.unlink()
    result = batch.index(None, opts)
    assert result["cached"] == 1 and result["ok"] == 1
    assert calls == [(vision.PROMPT, vision.preview(opts.folder / "Chicago River/copy.jpg"))]
    with sqlite3.connect(opts.database) as db:
        search = vision_review.search
        assert len(list(search(db, 1, "red", ["Chicago"]))) == 1
        assert not list(search(db, 1, "red", ["Chicago"], no_folders=True))
        assert len(list(search(db, 1, "lake", no_folders=True))) == 2
        assert not list(search(db, 1, "lake", visual_only=True))
        assert len(list(search(db, 1, "red", visual_only=True))) == 2


def test_background_uncertainty_is_still_in_debug(opts):
    batch.index(None, opts)
    with sqlite3.connect(opts.database) as db:
        obs = dict(json.loads(answer()), uncertain=["specific location", "time of day", "具体拍摄地点"])
        db.execute("UPDATE vision_results SET observation=?", (json.dumps(obs),))
        vision_review.read_run(db, 1)
        assert not any(vision_review.review_rows(db, opts).values())
        opts.debug = True
        assert len(vision_review.review_rows(db, opts)["Other results"]) == 1
    assert vision_review.needs_review(["specific location", "presence of people"])
    assert vision_review.needs_review(["specific plant species (likely forsythia)"])


def test_folder_overlap_in_publication_is_opt_in(publication):
    pub, db, attrs, name = publication
    obs = dict(json.loads(answer()), related=["shore"])
    db.execute("UPDATE vision_runs SET settings=?", (json.dumps(dict(parents=["shore", "Chicago"])),))
    db.execute("UPDATE vision_results SET observation=?", (json.dumps(obs),))
    change = pub.preview(db, attrs, 1, include_related=True)["changes"][0]
    assert change["sources"]["folder"] == []
    assert change["sources"]["related"] == ["shore"]
    assert "Chicago" not in change["add"]
    assert pub.preview(db, attrs, 1)["changes"][0]["add"] == obs["keywords"]
