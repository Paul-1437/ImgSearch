import base64
import io
import json
import sqlite3

import httpx
from PIL import Image
import pytest

from imgsearch import vision as v

VALID = dict(caption="red coat", caption_zh="红色外套", subjects=[
    dict(id="s1", label="person", attributes=["red coat"])],
    relationships=[], photography=[], uncertain=[])


@pytest.mark.parametrize("url", ["https://example.com:1234/v1", "http://localhost:1234@evil:80/v1",
                                 "http://127.0.0.1:0/v1", "http://localhost:1234/v1?x"])
def test_local_only(url):
    with pytest.raises(ValueError):
        v.endpoint(url)


def test_relation_validation():
    with pytest.raises(ValueError):
        v.validate(json.dumps(dict(VALID, relationships=[
            dict(subject="s1", action="under", object="s2")])))


def test_local_pipeline(tmp_path):
    image = tmp_path / "test.jpg"
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "private"
    Image.new("RGB", (1600, 800), "white").save(image, exif=exif)
    original = image.read_bytes()
    db = tmp_path / "vision.sqlite3"
    answers = iter(["red", "blue", "malformed", json.dumps(VALID)])
    sizes = []

    def handle(request):
        assert request.url.host == "127.0.0.1"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local"}]})
        assert request.url.path == "/v1/chat/completions"
        messages = json.loads(request.content)["messages"]
        assert len(messages) == 1
        url = messages[0]["content"][1]["image_url"]["url"]
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as sent:
            assert not sent.getexif()
            sizes.append(sent.size)
        return httpx.Response(200, json={"choices": [{"message": {"content": next(answers)}}]})

    with httpx.Client(base_url=v.endpoint(v.DEFAULT_URL), transport=httpx.MockTransport(handle)) as client:
        assert v.models(client) == ["local"]
        v.check(client, "local")
        v.analyze(client, "local", image, db)
    assert sizes == [(384, 384)] * 2 + [(640, 1280)] * 2
    assert image.read_bytes() == original
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT observation FROM observations").fetchall() == [(json.dumps(VALID),)]
    conn.close()


def test_text_only_server(monkeypatch):
    monkeypatch.setattr(v, "ask", lambda *a: "red")
    with pytest.raises(ValueError, match="Color check"):
        v.check(None, "local")


def test_invalid_response_never_saved(monkeypatch, tmp_path):
    image = tmp_path / "test.jpg"
    Image.new("RGB", (100, 100)).save(image)
    db = tmp_path / "vision.sqlite3"
    monkeypatch.setattr(v, "ask", lambda *a: "{}")
    with pytest.raises(ValueError, match="twice"):
        v.analyze(None, "local", image, db)
    assert not db.exists()


def test_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv("IMGSEARCH_VISION_KEY", "fallback")
    assert v.server_key(None) == "fallback"
    path = tmp_path / ".env"
    path.write_text('OTHER=ignored\nIMGSEARCH_VISION_KEY="test=key"\n')
    assert v.server_key(path) == "test=key"
    path.write_text('OTHER=ignored\n')
    with pytest.raises(ValueError):
        v.server_key(path)


def test_benchmark_has_no_persistent_results(tmp_path, monkeypatch):
    path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 100)).save(path)
    answers = iter(["{}", json.dumps(VALID), json.dumps(VALID)])
    monkeypatch.setattr(v, "ask", lambda *a: next(answers))
    result = v.benchmark(None, "local", [path, path])
    assert [s["attempts"] for s in result["samples"]] == [2, 1]
    assert result["photos_per_minute"] > 0
    assert "caption" not in json.dumps(result)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("model,mode,disabled", [
    ("Qwen4-35B-A3B-oQ4h-mtp", "auto", True),
    ("Qwen4", "server", False),
    ("other", "auto", False),
    ("other", "off", True),
])
def test_reasoning_setting(model, mode, disabled):
    def handle(request):
        payload = json.loads(request.content)
        if disabled:
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert "chat_template_kwargs" not in payload
        return httpx.Response(200, json={"choices": [{"message": {"content": "blue"}}]})

    with httpx.Client(base_url=v.DEFAULT_URL, transport=httpx.MockTransport(handle)) as client:
        assert v.ask(client, model, "color?", b"test", reasoning=mode) == "blue"



def test_standard_retry_clarifies_schema(tmp_path, monkeypatch):
    path = tmp_path / "test.jpg"
    Image.new("RGB", (80, 40)).save(path)
    prompts = []

    def ask(client, model, prompt, *args):
        prompts.append(prompt)
        return "{}" if len(prompts) == 1 else json.dumps(VALID)

    monkeypatch.setattr(v, "ask", ask)
    assert v.analyze(None, "local", path)["attempts"] == 2
    assert prompts == [v.PROMPT, v.PROMPT + v.RETRY_HINT]
