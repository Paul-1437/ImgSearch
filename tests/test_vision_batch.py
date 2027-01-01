import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from imgsearch import vision, vision_batch as batch, vision_review
from imgsearch.vision import ask as real_ask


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
    plan = pub.preview(db, attrs, 1, with_record=False)["plan"]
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
    db.execute("UPDATE vision_runs SET settings=?", (json.dumps(dict(model="local", parents=["shore", "Chicago"])),))
    db.execute("UPDATE vision_results SET observation=?", (json.dumps(obs),))
    change = pub.preview(db, attrs, 1, include_related=True)["changes"][0]
    assert change["sources"]["folder"] == []
    assert change["sources"]["related"] == ["shore"]
    assert "Chicago" not in change["add"]
    assert pub.preview(db, attrs, 1)["changes"][0]["add"] == obs["keywords"]


def test_photo_metadata(publication, monkeypatch, opts):
    pub, db, attrs, name = publication
    monkeypatch.setattr(pub, "spotlight_info", lambda path: {})
    plan = pub.preview(db, attrs, 1, with_description=True, with_record=True)["plan"]
    assert not attrs.writes
    assert not pub.execute(db, attrs, plan, "apply")["conflicts"]
    path = opts.folder / "first.jpg"
    seen = pub.inspect_photo(attrs, path)
    assert seen["description"].endswith("红色") and seen["image_matches"]
    assert seen["recognition"]["version"] == 2
    assert seen["recognition"]["observation"] == json.loads(answer())
    assert not {"parents", "endpoint", "root", "relative"} & seen["recognition"].keys()
    assert seen["recognition"]["added_keywords"] == seen["keywords"]
    assert not pub.execute(db, attrs, plan, "undo")["conflicts"]
    assert all(attrs.get(name, field) is None for field in (pub.FIELD, pub.DESCRIPTION, pub.RECORD))


def test_protect_descriptions(publication, monkeypatch):
    pub, db, attrs, name = publication
    monkeypatch.setattr(pub, "spotlight_info", lambda path: {"kMDItemDescription": "existing"})
    assert pub.preview(db, attrs, 1, with_description=True)["skipped"]
    monkeypatch.setattr(pub, "spotlight_info", lambda path: {})
    attrs.set(name, pub.DESCRIPTION, b"existing")
    assert pub.preview(db, attrs, 1, with_description=True)["skipped"]
    attrs.set(name, pub.RECORD, b"existing")
    assert pub.preview(db, attrs, 1)["skipped"]
    plan = pub.preview(db, attrs, 1, with_record=False)["plan"]
    assert not pub.execute(db, attrs, plan, "apply")["conflicts"]
    assert attrs.get(name, pub.DESCRIPTION) == attrs.get(name, pub.RECORD) == b"existing"


@pytest.mark.parametrize("resume", ["apply", "undo"])
def test_partial_photo_metadata(publication, monkeypatch, resume):
    pub, db, attrs, name = publication
    monkeypatch.setattr(pub, "spotlight_info", lambda path: {})
    plan = pub.preview(db, attrs, 1, with_description=True, with_record=True)["plan"]
    actual = attrs.set

    def stop(*args):
        actual(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(attrs, "set", stop)
    with pytest.raises(KeyboardInterrupt):
        pub.execute(db, attrs, plan, "apply")
    monkeypatch.setattr(attrs, "set", actual)
    assert pub.execute(db, attrs, plan, "verify")["conflicts"]
    assert not pub.execute(db, attrs, plan, resume)["conflicts"]
    if resume == "apply":
        attrs.set(name, pub.DESCRIPTION, b"user edit")
        assert pub.execute(db, attrs, plan, "undo")["conflicts"]
        assert attrs.get(name, pub.RECORD) and attrs.get(name, pub.FIELD)
    else:
        assert attrs.get(name, pub.FIELD) is None


def publish_record(publication, monkeypatch):
    pub, db, attrs, name = publication
    plan = pub.preview(db, attrs, 1)["plan"]
    assert pub.execute(db, attrs, plan, "apply")["results"][0]["state"] == "applied"
    monkeypatch.setattr(batch.photo_record, "reader", lambda: attrs)
    return attrs, name


def test_restore_without_database_or_model(publication, opts, monkeypatch, capsys):
    from imgsearch.cli import main
    pub, original, _, _ = publication
    attrs, name = publish_record(publication, monkeypatch)
    # Rebuild in a new folder without any dependence on the old path.
    new_root = opts.folder.parent / "NewLibrary"
    new_root.mkdir()
    raw = attrs.get(name, pub.RECORD)
    moved = (opts.folder / "first.jpg").rename(new_root / "moved.jpg")
    attrs.set(str(moved), pub.RECORD, raw)
    restored = opts.folder.parent / "empty.sqlite"
    restored.touch()
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("Unexpected HTTP client"))
    monkeypatch.setattr(vision, "analyze", lambda *a, **kw: pytest.fail("Unexpected inference"))
    args = ["vision", "index", str(new_root), "--database", str(restored), "--model", opts.model,
            "--url", opts.url, "--key-file", "missing.env", "--concurrency", "8", "--allow-sleep"]
    assert main(args + ["--offline"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["restored"] == 1 and result["cached"] == result["ok"] == result["failed"] == 0
    assert result["color_check"] == "skipped"
    with sqlite3.connect(restored) as db:
        query = "SELECT * FROM vision_results"
        assert db.execute(query).fetchall() == [tuple(r) for r in original.execute(query)]
        assert next(vision_review.search(db, 1, "红色"))["path"] == str(moved)
        assert list(vision_review.search(db, 1, "NewLibrary"))
        assert not list(vision_review.search(db, 1, "NewLibrary", no_folders=True))
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["restored"] == 1


@pytest.mark.parametrize("problem", ["missing", "v1", "bad_json", "checksum", "bad_observation",
                                     "oversized", "image", "revision", "compact", "model"])
def test_offline_miss_never_runs_inference(publication, opts, monkeypatch, problem):
    pub, _, _, _ = publication
    attrs, name = publish_record(publication, monkeypatch)
    raw = attrs.get(name, pub.RECORD)
    if problem == "missing":
        attrs.remove(name, pub.RECORD)
    elif problem == "image":
        (opts.folder / "first.jpg").write_bytes(b"edited")
    elif problem in {"revision", "model", "compact"}:
        setattr(opts, problem, True if problem == "compact" else "different")
    else:
        record = json.loads(raw)
        record["observation"]["caption"] = 42
        if problem == "bad_observation":
            record.pop("checksum")
            record["checksum"] = batch.hashlib.sha256(batch.photo_record.encode(record)).hexdigest()
        corrupt = {"v1": b'{"version":1}', "bad_json": b"{", "oversized": b"x" * 65537}
        attrs.set(name, pub.RECORD, corrupt.get(problem, json.dumps(record).encode()))
    opts.database = opts.folder.parent / "blank.sqlite"
    opts.offline = True
    report = batch.index(None, opts, connect=lambda: pytest.fail("Unexpected model connection"))
    assert report["state"] == "partial" and report["failed"] == 1
    with sqlite3.connect(opts.database) as db:
        assert db.execute("SELECT COUNT(*) FROM vision_results").fetchone()[0] == 0


def test_automatic_recovery_mixed_folder(publication, opts, monkeypatch):
    publish_record(publication, monkeypatch)
    opts.database = opts.folder.parent / "other.sqlite"
    opts.concurrency = 8
    Image.new("RGB", (64, 64), "blue").save(opts.folder / "second.jpg")
    connections = []
    report = batch.index(None, opts, connect=lambda: connections.append(True))
    assert report["restored"] == report["ok"] == len(connections) == 1
    assert report["state"] == "complete"


def test_offline_partial_and_legacy_inspection(publication, opts, monkeypatch):
    pub, _, _, _ = publication
    attrs, name = publish_record(publication, monkeypatch)
    opts.database = opts.folder.parent / "other.sqlite"
    opts.offline = True
    Image.new("RGB", (64, 64), "blue").save(opts.folder / "second.jpg")
    report = batch.index(None, opts, connect=lambda: pytest.fail("Unexpected connection"))
    assert report["restored"] == report["failed"] == 1
    assert report["state"] == "partial"
    record = json.loads(attrs.get(name, pub.RECORD))
    legacy = {k: record[k] for k in ("model", "sha256", "cache_key", "added_keywords")}
    attrs.set(name, pub.RECORD, json.dumps(dict(legacy, version=1)).encode())
    assert pub.inspect_photo(attrs, opts.folder / "first.jpg")["image_matches"]


@pytest.mark.skipif(batch.sys.platform != "darwin", reason="Requires real macOS attributes")
def test_real_photo_record_roundtrip(opts, monkeypatch):
    """Only Spotlight's asynchronous importer is stubbed. Use a disposable JPEG."""
    from imgsearch import publication as pub
    from imgsearch.finder_tags import MacXattr

    monkeypatch.setattr(pub, "spotlight_info", lambda path: {})
    attrs = MacXattr()
    path = opts.folder / "first.jpg"
    sha = pub.digest(path)
    first = batch.index(None, opts)
    with sqlite3.connect(opts.database) as original:
        plan = pub.preview(original, attrs, first["run"], with_record=True, with_description=True)["plan"]
        assert not pub.execute(original, attrs, plan, "apply")["conflicts"]
        moved = path.rename(opts.folder / "renamed.jpg")
        try:
            assert pub.inspect_photo(attrs, moved)["image_matches"]
            opts.database = opts.folder.parent / "recovered.sqlite"
            opts.offline = True
            result = batch.index(None, opts, connect=lambda: pytest.fail("Unexpected model connection"))
            assert result["restored"] == 1 and result["state"] == "complete"
            with sqlite3.connect(opts.database) as recovered:
                assert next(vision_review.search(recovered, 1, "红色"))["path"] == str(moved)
        finally:
            moved.rename(path)
            assert not pub.execute(original, attrs, plan, "undo")["conflicts"]
        assert pub.digest(path) == sha
        assert all(attrs.get(str(path), field) is None for field in (pub.FIELD, pub.DESCRIPTION, pub.RECORD))

@pytest.mark.parametrize("flags, expected", [([], True), (["--with-record"], True), (["--no-record"], False)])
def test_cli_record_default(publication, opts, monkeypatch, capsys, flags, expected):
    from imgsearch.cli import main
    pub, db, attrs, name = publication
    monkeypatch.setattr(pub, "MacXattr", lambda: attrs)
    assert main(["metadata", "preview", "--run", "1", "--database", str(opts.database), *flags]) == 0
    change = json.loads(capsys.readouterr().out)["changes"][0]
    assert (change["recognition"] is not None) == expected
    assert change["description"] is None and not attrs.writes


def test_refresh_record_undo_and_conflicts(publication, monkeypatch):
    from imgsearch import search_terms
    pub, db, attrs, name = publication
    first = pub.preview(db, attrs, 1)["plan"]
    assert not pub.execute(db, attrs, first, "apply")["conflicts"]
    fields = (pub.FIELD, pub.RECORD)
    original = [attrs.get(name, field) for field in fields]
    assert not pub.preview(db, attrs, 1, refresh_record=True)["changes"]
    monkeypatch.setitem(search_terms.VISUAL_PAIRS, ("red color", "红色"), ("red",))
    refresh = pub.preview(db, attrs, 1, refresh_record=True)
    assert refresh["changes"][0]["add"] == ["red color"]
    plan = refresh["plan"]
    assert not pub.execute(db, attrs, plan, "apply")["conflicts"]
    assert pub.photo_record.parse(attrs.get(name, pub.RECORD))["added_keywords"] == ["red", "红色", "red color"]
    assert pub.execute(db, attrs, first, "undo")["conflicts"]
    assert not pub.execute(db, attrs, plan, "undo")["conflicts"]
    assert original == [attrs.get(name, field) for field in fields]
    attrs.set(name, pub.FIELD, pub.plistlib.dumps(["red"]))
    assert pub.preview(db, attrs, 1, refresh_record=True)["skipped"]
    attrs.set(name, pub.FIELD, original[0])
    attrs.set(name, pub.RECORD, b'{"version":1}')
    assert pub.preview(db, attrs, 1, refresh_record=True)["skipped"]


def test_attribute_precedence_preserves_history_and_duplicates(publication, opts, monkeypatch):
    pub, db, attrs, name = publication
    publish_record(publication, monkeypatch)
    row = dict(next(vision_review.items(db, 1)))
    row["observation"] = json.dumps(dict(json.loads(answer()), caption="New on photo"))
    record = pub.photo_record.build(row, opts.model, ["red", "红色"])
    attrs.set(name, pub.RECORD, pub.photo_record.encode(record))
    other = opts.folder / "copy.jpg"
    other.write_bytes((opts.folder / "first.jpg").read_bytes())
    opts.offline = True
    report = batch.index(None, opts, connect=lambda: pytest.fail("No connection"))
    assert report["restored"] == report["cached"] == 1
    assert not list(vision_review.search(db, 1, "New on photo"))
    assert [r["path"] for r in vision_review.search(db, 2, "New on photo")] == [name]
    assert pub.preview(db, attrs, 2, [2], refresh_record=True)["skipped"][0]["reason"] == "No new keywords"
    attrs.set(name, pub.RECORD, b"corrupt")
    assert batch.index(None, opts)["cached"] == 2


def test_verified_cleanup_guards_shared_and_pending(publication, opts, monkeypatch):
    from imgsearch import finder_tags, vision_clear
    pub, db, attrs, name = publication
    other = opts.folder / "unpublished.jpg"
    other.write_bytes((opts.folder / "first.jpg").read_bytes())
    batch.index(None, opts)
    publish_record(publication, monkeypatch)
    monkeypatch.setattr(finder_tags, "MacXattr", lambda: attrs)

    def cache(token=None):
        return vision_clear.clear(opts.database, opts.folder, token, verified_only=True)

    preview = cache()
    assert preview["states"] == {"pending": 1, "verified": 2}
    assert preview["shared_entries_kept"] == 1 and preview["cache_entries_to_remove"] == 0
    assert preview["preview"] and preview["confirm"]
    raw = attrs.get(name, pub.FIELD)
    attrs.remove(name, pub.FIELD)
    assert cache()["states"]["published"] == 2
    with pytest.raises(ValueError, match="Confirmation"):
        cache(preview["confirm"])
    attrs.set(name, pub.FIELD, raw)
    other.rename(opts.folder / "moved.jpg")
    assert cache()["states"]["unavailable"] == 1
    with pytest.raises(ValueError, match="Confirmation"):
        cache(preview["confirm"])
    assert not cache(cache()["confirm"])["preview"]
    assert db.execute("SELECT count(*) FROM vision_results").fetchone()[0] == 1
    assert db.execute("SELECT relative FROM vision_items").fetchone()[0] == other.name
    assert not pub.execute(db, attrs, 1, "undo")["conflicts"]


@pytest.mark.parametrize("problem", ["edited", "malformed", "legacy", "other-profile", "link"])
def test_cache_never_drops_unverified(publication, opts, monkeypatch, problem):
    from imgsearch import finder_tags, vision_clear
    pub, db, attrs, name = publication
    publish_record(publication, monkeypatch)
    monkeypatch.setattr(finder_tags, "MacXattr", lambda: attrs)
    path = opts.folder / "first.jpg"
    if problem == "edited":
        path.write_bytes(b"edited")
    elif problem == "malformed":
        attrs.set(name, pub.RECORD, b"{}")
    elif problem == "legacy":
        attrs.set(name, pub.RECORD, b'{"version":1}')
    elif problem == "link":
        path.symlink_to(path.rename(opts.folder / "other.jpg"))
    else:
        row = next(vision_review.items(db, 1))
        attrs.set(name, pub.RECORD, pub.photo_record.encode(pub.photo_record.build(row, "different", [])))
    report = vision_clear.clear(opts.database, opts.folder, verified_only=True)
    assert report["confirm"] is None and report["records"] == 0


@pytest.mark.parametrize("resume", ["apply", "undo"])
def test_manifest_resumes_interruption_without_cache(publication, opts, monkeypatch, resume):
    pub, db, attrs, name = publication
    folder = opts.folder.parent / "undo"
    pub.preview(db, attrs, 1, journal=folder)
    assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='keyword_plans'").fetchone()
    actual = attrs.set

    def stop(*args):
        actual(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(attrs, "set", stop)
    with pytest.raises(KeyboardInterrupt):
        pub.execute(None, attrs, folder, "apply")
    assert pub.execute(None, attrs, folder, "verify")["conflicts"]
    monkeypatch.setattr(attrs, "set", actual)
    assert not pub.execute(None, attrs, folder, resume)["conflicts"]
    if resume == "apply":
        assert attrs.get(name, pub.RECORD)
        assert not pub.execute(None, attrs, folder, "undo")["conflicts"]
    assert attrs.get(name, pub.FIELD) is None and attrs.get(name, pub.RECORD) is None


def test_export_legacy_and_guard_manifest(publication, opts, monkeypatch, capsys):
    from imgsearch.cli import main
    pub, db, attrs, name = publication
    publish_record(publication, monkeypatch)
    folder = opts.folder.parent / "backup"
    monkeypatch.setattr(pub, "MacXattr", lambda: attrs)
    args = ["metadata", "export", "--plan", "1", "--database", str(opts.database), "--manifest", str(folder)]
    assert main(args) == 0 and main(args) == 1
    assert db.execute("SELECT state FROM keyword_changes").fetchone()[0] == "applied"
    assert not pub.execute(None, attrs, folder, "verify")["conflicts"]
    path = folder / "1.plist"
    before = path.read_bytes()
    data = pub.plistlib.loads(before)
    data["original"] = b"changed"
    path.write_bytes(pub.plistlib.dumps(data, fmt=pub.plistlib.FMT_BINARY))
    with pytest.raises(ValueError, match="Damaged"):
        pub.execute(None, attrs, folder, "undo")
    path.write_bytes(before)
    assert not pub.execute(None, attrs, folder, "undo")["conflicts"]
    assert attrs.get(name, pub.FIELD) is None


@pytest.mark.skipif(batch.sys.platform != "darwin", reason="Requires real macOS attributes")
def test_standalone_cli_lifecycle(opts, monkeypatch, capsys):
    from imgsearch.cli import main
    from imgsearch import publication as pub
    monkeypatch.setattr(pub, "spotlight", lambda path: [])
    batch.index(None, opts)
    photo = opts.folder / "first.jpg"
    initial = pub.digest(photo)
    database = ["--database", str(opts.database)]
    assert main(["metadata", "preview", "--run", "1", *database]) == 0
    plan = ["--plan", json.loads(capsys.readouterr().out)["plan"]]
    assert main(["metadata", "apply", *plan, "--yes"]) == 0
    capsys.readouterr()
    cache = ["vision", "cache", str(opts.folder), *database]
    assert main(cache) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["cache_entries_to_remove"] == 1
    assert main([*cache, "--confirm", preview["confirm"]]) == 0
    with sqlite3.connect(opts.database) as db:
        assert not db.execute("SELECT * FROM vision_results").fetchall()
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("Opened SQLite"))
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: pytest.fail("Opened HTTP"))
    moved = photo.rename(opts.folder / "moved.jpg")
    assert main(["metadata", "scan", str(opts.folder)]) == 0
    assert main(["metadata", "verify", *plan]) == 2
    moved.rename(photo)
    assert main(["metadata", "verify", *plan]) == 0
    assert main(["metadata", "undo", *plan, "--yes"]) == 0
    assert main(["metadata", "scan", str(opts.folder)]) == 2
    assert pub.digest(photo) == initial


def test_independent_refresh_journals_and_undo_order(publication, opts, monkeypatch):
    from imgsearch import search_terms
    pub, db, attrs, name = publication
    first, second = (opts.folder.parent / f"plan-{n}" for n in (1, 2))
    attrs.set(name, pub.FIELD, pub.plistlib.dumps(["personal"]))
    pub.preview(db, attrs, 1, journal=first)
    assert not pub.execute(None, attrs, first, "apply")["conflicts"]
    original = attrs.get(name, pub.RECORD)
    monkeypatch.setitem(search_terms.VISUAL_PAIRS, ("red color", "红色"), ("red",))
    pub.preview(db, attrs, 1, journal=second, refresh_record=True)
    assert not pub.execute(None, attrs, second, "apply")["conflicts"]
    assert pub.execute(None, attrs, first, "undo")["conflicts"]
    moved = second.rename(opts.folder.parent / "relocated")
    assert not pub.execute(None, attrs, moved, "undo")["conflicts"]
    assert attrs.get(name, pub.RECORD) == original
    assert not pub.execute(None, attrs, first, "undo")["conflicts"]
    assert pub.decode(attrs.get(name, pub.FIELD)) == ["personal"]


def test_disconnect_during_cleanup_rolls_back(publication, opts, monkeypatch):
    from imgsearch import finder_tags, photo_audit, vision_clear
    pub, db, attrs, name = publication
    publish_record(publication, monkeypatch)
    monkeypatch.setattr(finder_tags, "MacXattr", lambda: attrs)
    preview = vision_clear.clear(opts.database, opts.folder, verified_only=True)
    check = photo_audit.audit

    def disconnect(*args):
        result = check(*args)
        opts.folder.rename(opts.folder.parent / "offline")
        return result

    monkeypatch.setattr(photo_audit, "audit", disconnect)
    with pytest.raises(FileNotFoundError):
        vision_clear.clear(opts.database, opts.folder, preview["confirm"], verified_only=True)
    assert db.execute("SELECT count(*) FROM vision_results").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM vision_items").fetchone()[0] == 1


@pytest.mark.parametrize("failure,delays", [
    (b'  {"type":"error","error":{"omlx_code":"prefill_memory_aborted"}}', [25, 60]),
    (b'{"error":{"omlx_code":"decode_memory_exceeded"}}', [25, 60]),
    (b'{"choices":[]}', [5, 20]),
    (b'not-json', [5, 20]),
])
def test_keepalive_recovery(opts, monkeypatch, failure, delays):
    waits = []
    monkeypatch.setattr(batch.time, "sleep", waits.append)

    def handle(request):
        if len(waits) < 2:
            return httpx.Response(200, content=failure)
        return httpx.Response(200, json={"choices": [{"message": {"content": answer()}}]})

    monkeypatch.setattr(vision, "ask", real_ask)
    with httpx.Client(base_url=vision.DEFAULT_URL, transport=httpx.MockTransport(handle)) as client:
        assert batch.index(client, opts)["ok"] == 1
    assert waits == delays
    assert batch.index(None, opts)["cached"] == 1


def test_keepalive_outage_pauses_and_resumes(opts, monkeypatch, capsys):
    waits = []
    monkeypatch.setattr(batch.time, "sleep", waits.append)
    with monkeypatch.context() as patch:
        patch.setattr(vision, "ask", real_ask)

        def handle(request):
            return httpx.Response(200, json={"error": {"omlx_code": "prefill_memory_aborted",
                                                        "message": "private detail"}})

        with httpx.Client(base_url=vision.DEFAULT_URL, transport=httpx.MockTransport(handle)) as client:
            with pytest.raises(vision.ServerReplyError, match="memory limit"):
                batch.index(client, opts)
    assert waits == [25, 60]
    assert "private detail" not in capsys.readouterr().err
    with sqlite3.connect(opts.database) as db:
        assert db.execute("SELECT state FROM vision_runs").fetchone() == ("paused",)
        assert db.execute("SELECT count(*) FROM vision_results").fetchone() == (0,)
    assert batch.index(None, opts)["ok"] == 1


def test_bad_reply_isolated_and_startup_retries(opts, monkeypatch):
    Image.new("RGB", (36, 48), "white").save(opts.folder / "second.png")
    waits = []
    monkeypatch.setattr(batch.time, "sleep", waits.append)

    def connect():
        if not waits:
            raise vision.ServerReplyError(memory=True)
        return object()

    replies = iter([False, False, False, True])

    def send(*args):
        if not next(replies):
            raise vision.InvalidReply("Missing chat completion")
        return answer()

    monkeypatch.setattr(vision, "ask", send)
    result = batch.index(None, opts, connect=connect)
    assert waits == [25, 5, 20]
    assert (result["failed"], result["ok"], result["state"]) == (1, 1, "partial")


def test_eta_excludes_cached_time_and_count(opts, monkeypatch, capsys):
    assert batch.index(None, opts)["ok"] == 1
    capsys.readouterr()
    for name, color in [("second", "blue"), ("third", "red"), ("z", "green")]:
        Image.new("RGB", (36, 48), color).save(opts.folder / f"{name}.jpg")
    now = 0
    original = batch.fingerprint

    def fingerprint(root, relative, profile):
        nonlocal now
        if relative.name in ("first.jpg", "third.jpg"):
            now += 90
        return original(root, relative, profile)

    def ask(*args):
        nonlocal now
        now += 30
        return answer()

    monkeypatch.setattr(batch, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(batch, "fingerprint", fingerprint)
    monkeypatch.setattr(vision, "ask", ask)
    assert batch.index(None, opts)["seconds"] == 240
    output = capsys.readouterr().err
    assert "[1/4] cached  0.00 new/min  ETA --" in output
    assert "[2/4] ok  2.00 new/min  ETA 1.0 min" in output
    assert "[3/4] cached  2.00 new/min  ETA 0.5 min" in output
    assert "[4/4] ok  2.00 new/min  ETA 0.0 min" in output


def test_cache_success_output(opts, capsys):
    from imgsearch.vision_clear import run_clear

    batch.index(None, opts)
    capsys.readouterr()
    opts.operation, opts.confirm = "clear", None
    assert run_clear(opts) == 0
    out, err = capsys.readouterr()
    preview = json.loads(out)
    assert preview["preview"] and err == "Success! Preview only. No cache entries were deleted.\n"

    opts.confirm = "invalid"
    assert run_clear(opts) == 1
    out, err = capsys.readouterr()
    assert not out and "Cache error" in err and "Success" not in err

    opts.confirm = preview["confirm"]
    assert run_clear(opts) == 0
    out, err = capsys.readouterr()
    assert not json.loads(out)["preview"]
    assert err == "Success! Cache cleanup complete. Removed 1 cache entry.\n"
