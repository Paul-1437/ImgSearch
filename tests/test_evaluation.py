import json
from pathlib import Path
import sqlite3

import httpx
import pytest

from imgsearch.cli import main
from imgsearch.evaluation import evaluate
from imgsearch.search_terms import contains, vocabulary
from imgsearch.vision_batch import SCHEMA
from imgsearch.vision_review import search


@pytest.fixture
def library(tmp_path):
    path = tmp_path / "test.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO vision_runs(id,root,settings,total,state) VALUES(1,?,'{}',3,'complete')",
                   (str(tmp_path / "Flowers"),))
        for n, words, caption, zh in [(1, ["bird", "鸟"], "Bird on a branch", "树枝上的鸟"),
                                      (2, ["bird", "鸟"], "Flying", "飞行"),
                                      (3, ["aerial view", "鸟瞰"], "Aerial", "鸟瞰图")]:
            obs = dict(keywords=words, caption=caption, caption_zh=zh, subjects=[], related=["sky"])
            db.execute("INSERT INTO vision_results VALUES(?,?,?,1,1)", (str(n), str(n), json.dumps(obs)))
            db.execute("INSERT INTO vision_items VALUES(1,?,?,'ok',?,NULL)", (n, f"{n}.jpg", str(n)))
    db.close()
    return path


def case(en, zh, expected):
    return dict(en=en.split("+"), zh=zh.split("+"), expected=expected)


def test_evaluate_cli_is_read_only(library, tmp_path, monkeypatch, capsys):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(dict(run=1, cases=[
        case("bird+branch", "鸟+树枝", [1, 2]), case("bird", "鸟", [1]),
        case("ship", "船", []), case("bird", "船", [])])))
    before = library.read_bytes()
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("Unexpected HTTP"))
    assert main(["vision", "evaluate", "--run", "1", "--cases", str(cases), "--database", str(library)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert str(tmp_path) not in str(result)
    assert result["results"][0]["zh"]["missed"] == [2]
    assert result["results"][1]["en"]["extra"] == [2]
    assert result["summary"]["same_files"] == 3
    assert result["summary"]["en"] == dict(tp=2, fp=3, fn=1, precision=.4, recall=.66667,
                                           positive_queries=2, hit_at_10=1, negative_queries=2,
                                           correct_empty=1)
    assert library.read_bytes() == before


@pytest.mark.parametrize("mode", ["all", "no-folders", "visual-only", "keywords"])
def test_scope_and_real_search(library, mode):
    cases = [case(s, "鸟", []) for s in ["flowers", "sky", "branch", "bird"]]
    doc = dict(run=1, cases=cases, numbers=[1, 3])
    with sqlite3.connect(library) as db:
        report = evaluate(db, 1, doc, mode)
        assert report["photos"] == 2
        for row in report["results"]:
            terms = row["en"]["terms"]
            if mode == "keywords":
                assert row["en"]["hits"] == ([1] if terms == ["bird"] else [])
            else:
                rows = search(db, 1, *terms, no_folders=mode == "no-folders", visual_only=mode == "visual-only")
                assert row["en"]["hits"] == [r["number"] for r in rows if r["number"] != 2]
        assert report["summary"]["en"]["recall"] is None
        doc["identity"] = report["identity"]
        cases[-1]["exclude"] = [1]
        assert evaluate(db, 1, doc, mode)["results"][-1]["zh"]["hits"] == []
        db.execute("UPDATE vision_results SET sha='replaced' WHERE cache_key='1'")
        with pytest.raises(ValueError, match="identities"):
            evaluate(db, 1, doc, mode)


@pytest.mark.parametrize("bad", [{"expected": [True]}, {"expected": [1, 1]}, {"expected": [4]},
                                 {"exclude": [1]}, {"en": "sky"}, {"zh": [" "]}])
def test_bad_cases(library, bad):
    with sqlite3.connect(library) as db, pytest.raises(ValueError):
        evaluate(db, 1, dict(run=1, cases=[case("sky", "天空", [1]) | bad]))


def test_incomplete_snapshot_requires_explicit_scope(library):
    with sqlite3.connect(library) as db:
        db.execute("DELETE FROM vision_items WHERE number=2")
        doc = dict(run=1, cases=[case("bird", "鸟", [1])])
        with pytest.raises(ValueError, match="coverage"):
            evaluate(db, 1, doc)
        doc["numbers"] = [1, 3]
        assert evaluate(db, 1, doc)["summary"]["en"]["precision"] == 1
        db.execute("DELETE FROM vision_results WHERE cache_key='1'")
        with pytest.raises(ValueError, match="Missing observation"):
            evaluate(db, 1, doc)


def test_detail_evidence_stays_separate():
    obs = dict(caption="Photo", caption_zh="照片", keywords=["streetlamp"], subjects=[
        dict(label="man", attributes=["wearing sunglasses"]),
        dict(label="woman", attributes=["wearing a white bucket hat"])])
    before = json.dumps(obs)
    terms = vocabulary(obs, Path("Photos"), "x.jpg")
    assert {"sunglasses", "太阳镜", "hat", "帽子", "street light", "路灯"} <= set(terms["visual"])
    assert {"two people", "两个人"} <= set(terms["related"])
    assert "two people" not in terms["visual"]
    assert json.dumps(obs) == before
    obs["subjects"] = [dict(label="person", attributes=["not wearing sunglasses", "possibly a hat"])]
    terms = vocabulary(obs, Path("Hat"), "sunglasses/x.jpg")
    assert not {"hat", "sunglasses"} & set(terms["visual"])
    assert "two people" not in terms["related"]


def test_false_substrings():
    for phrase, wrong, right in [("鸟", "鸟瞰图", "鸟瞰图中有小鸟"),
                                 ("bird", "bird’s-eye view", "hummingbird"),
                                 ("hat", "that", "bucket hats"),
                                 ("光秃的树", "光秃的树枝", "光秃的树木"),
                                 ("bare tree", "bare tree branches", "bare trees")]:
        assert not contains(wrong, phrase)
        assert contains(right, phrase)
