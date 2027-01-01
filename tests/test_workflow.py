import json
from pathlib import Path
import sys

import httpx
from PIL import Image
import pytest

from imgsearch import publication, vision, workflow, search_terms
from imgsearch.cli import main


def test_program_local_settings(monkeypatch, tmp_path):
    from imgsearch import config
    for name in ("IMGSEARCH_VISION_URL", "IMGSEARCH_VISION_MODEL"):
        monkeypatch.delenv(name, raising=False)
    config.DATA.mkdir()
    (config.DATA / "model.json").write_text(json.dumps(dict(model="local", url="http://127.0.0.1:7777/v1")))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workflow, "start", lambda args: args)
    monkeypatch.setattr(vision, "run", lambda args: args)
    for command in (["index"], ["vision", "index"]):
        args = main([*command, "."])
        assert args.model == "local" and args.url.endswith(":7777/v1")
        assert args.database == config.DATA / "vision.sqlite3"
    monkeypatch.setenv("IMGSEARCH_VISION_MODEL", "env")
    assert main(["index", "."]).model == "env"
    assert main(["index", ".", "--model", "flag"]).model == "flag"
    assert config.index_dir(tmp_path).is_relative_to(config.DATA)


def test_command_split(monkeypatch, tmp_path):
    monkeypatch.delenv("IMGSEARCH_VISION_URL", raising=False)
    monkeypatch.delenv("IMGSEARCH_VISION_MODEL", raising=False)
    monkeypatch.setattr(workflow, "start", lambda args: args)
    args = main(["index", str(tmp_path)])
    assert args.publish and not args.dry_run and not args.offline
    assert args.url == workflow.URL and args.model == workflow.MODEL
    assert args.concurrency == 1 and args.reasoning == "auto"
    with pytest.raises(SystemExit):
        main(["index", str(tmp_path), "--reset"])
    assert main(["undo", "--plan", "1"]) == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Real macOS photo attributes")
def test_one_command(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "Secret folder"
    folder.mkdir()
    photo = folder / "test.jpg"
    Image.new("RGB", (64, 64), "red").save(photo)
    original = photo.read_bytes()
    attrs = publication.MacXattr()
    name = str(photo)
    user = publication.plistlib.dumps(["personal"])
    attrs.set(name, publication.FIELD, user)
    monkeypatch.setattr(workflow, "DATABASE", tmp_path / "cache.sqlite")
    monkeypatch.setattr(vision, "server_key", lambda path: None)
    monkeypatch.setattr(vision, "models", lambda _: [workflow.MODEL])
    monkeypatch.setattr(vision, "check", lambda *a: None)
    monkeypatch.setenv("IMGSEARCH_VISION_MODEL", workflow.MODEL)
    monkeypatch.setattr(vision, "ask", lambda *a: json.dumps(dict(
        caption="Red", caption_zh="红色", subjects=[], relationships=[], photography=[],
        uncertain=["detail"], keywords=["red", "红色"], related=["unverified", "不确定"])))
    monkeypatch.setattr(publication, "spotlight",
                        lambda p: publication.decode(attrs.get(str(p), publication.FIELD)))
    monkeypatch.setattr(workflow, "indexed", lambda root, term: {photo.resolve()})

    def run(*extra, code=0):
        assert main(["index", str(folder), *extra]) == code
        return json.loads(capsys.readouterr().out)

    dry = run("--dry-run", "--review")
    assert Path(dry["review"]).exists() and dry["proposed"][0]["add"] == ["red", "红色"]
    assert attrs.get(name, publication.FIELD) == user and not dry["plan"]
    assert not list(tmp_path.glob("publication-*"))
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("Unexpected model connection"))
    first = run()
    assert first["searchable"] == first["published"] == 1 and first["review_numbers"] == [1]
    assert publication.decode(attrs.get(name, publication.FIELD)) == ["personal", "red", "红色"]
    assert attrs.get(name, publication.RECORD)
    again = run("--offline")
    assert again["unchanged"] == 1 and again["plan"] is None
    monkeypatch.setitem(search_terms.VISUAL_PAIRS, ("red color", "红色"), ("red",))
    refresh = run()
    assert refresh["published"] == 1
    assert main(["undo", "--plan", refresh["plan"]]) == 0
    assert main(["undo", "--plan", first["plan"]]) == 0
    capsys.readouterr()
    assert attrs.get(name, publication.FIELD) == user and not attrs.get(name, publication.RECORD)
    attrs.set(name, publication.RECORD, b"unknown")
    assert run("--offline", code=2)["skipped"]
    assert attrs.get(name, publication.RECORD) == b"unknown"
    assert photo.read_bytes() == original


def test_pending_requires_identity_and_keywords(tmp_path, monkeypatch):
    path = tmp_path / "a.jpg"
    photo = dict(number=3, path=str(path), terms=["red", "红色"])
    monkeypatch.setattr(workflow, "indexed", lambda *a: {tmp_path / "b.jpg"})
    monkeypatch.setattr(publication, "spotlight", lambda p: photo["terms"])
    assert workflow.pending_search(tmp_path, [photo], 0) == [3]
    monkeypatch.setattr(workflow, "indexed", lambda *a: {path})
    monkeypatch.setattr(publication, "spotlight", lambda p: ["red"])
    assert workflow.pending_search(tmp_path, [photo], 0) == [3]
