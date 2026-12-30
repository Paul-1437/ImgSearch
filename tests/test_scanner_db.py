import numpy as np
import pytest

from imgsearch.db import IndexDB, ModelMismatch
from imgsearch.scanner import FileEntry, make_plan, scan


def test_scan_allowlist_and_skips(library):
    rels = sorted(f.rel_path for f in scan(library))
    assert rels == [
        "city/b_blue1.jpg", "city/b_green2.jpg", "city/d_red3.png", "city/deep/c_blue2.jpg",
        "trip/a_green1.jpg", "trip/a_red1.jpg", "trip/a_red2.jpg",
    ]


def test_plan_new_modified_deleted_moved():
    known = {
        "same.jpg": (1, 100, 5), "mod.jpg": (2, 200, 6), "gone.jpg": (3, 300, 7), "old/mv.jpg": (4, 400, 8),
    }
    found = [
        FileEntry("same.jpg", 100, 5), FileEntry("mod.jpg", 999, 6), FileEntry("new.jpg", 50, 1),
        FileEntry("new/mv.jpg", 400, 8),
    ]
    plan = make_plan(found, known, {})
    assert plan.unchanged == 1
    assert sorted(f.rel_path for f in plan.to_index) == ["mod.jpg", "new.jpg"]
    assert plan.deleted == ["gone.jpg"]
    assert plan.moved == [("old/mv.jpg", "new/mv.jpg")]


def test_plan_ambiguous_move_is_not_guessed():
    known = {"a/x.jpg": (1, 10, 1), "b/x.jpg": (2, 10, 1)}
    found = [FileEntry("c/x.jpg", 10, 1)]
    plan = make_plan(found, known, {})
    assert plan.moved == []
    assert [f.rel_path for f in plan.to_index] == ["c/x.jpg"]
    assert sorted(plan.deleted) == ["a/x.jpg", "b/x.jpg"]


def test_plan_skips_known_unchanged_errors():
    plan = make_plan([FileEntry("bad.jpg", 10, 1)], {}, {"bad.jpg": (10, 1)})
    assert plan.to_index == [] and plan.skipped_known_errors == 1
    plan = make_plan([FileEntry("bad.jpg", 11, 2)], {}, {"bad.jpg": (10, 1)})   # file changed -> retry
    assert [f.rel_path for f in plan.to_index] == ["bad.jpg"]


def test_db_roundtrip_and_model_mismatch(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    db = IndexDB(root, model_name="m1", pretrained="p", dim=4)
    vec = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    i = db.upsert_image("a.jpg", 1, 2, 10, 20, "2024-01-01T00:00:00", "Cam", vec)
    db.commit()
    assert db.count() == 1 and db.get_image(i)["camera"] == "Cam"
    lib_id = db.library_id
    db.close()

    db2 = IndexDB(root, model_name="m1", pretrained="p", dim=4)
    assert db2.library_id == lib_id
    db2.close()
    with pytest.raises(ModelMismatch):
        IndexDB(root, model_name="other", pretrained="p", dim=4)
    with pytest.raises(ModelMismatch):
        IndexDB(root, model_name="m1", pretrained="p", dim=8)


def test_upsert_keeps_id_when_file_modified(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    db = IndexDB(root, model_name="m", pretrained="p", dim=2)
    v = np.array([1, 0], dtype=np.float32)
    a = db.upsert_image("a.jpg", 1, 1, None, None, None, None, v)
    b = db.upsert_image("a.jpg", 2, 2, None, None, None, None, v)
    assert a == b
    db.close()


def test_scan_includes_sony_hif_any_case(tmp_path):
    for name in ("a.hif", "b.HIF", "c.heic"):
        (tmp_path / name).write_bytes(b"x")
    assert sorted(f.rel_path for f in scan(tmp_path)) == ["a.hif", "b.HIF", "c.heic"]
