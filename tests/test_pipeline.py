import os
import shutil

import pytest
from PIL import Image

from conftest import make_jpeg
from imgsearch.db import IndexDB
from imgsearch.embedder import FakeEmbedder
from imgsearch.indexer import Indexer, IndexingError, thumb_path
from imgsearch.search import Filters, SearchIndex


def run_index(library, cache_dir, **kw):
    emb = FakeEmbedder()
    idx = Indexer(emb, cache_dir)
    idx.run(library, **kw)
    return emb, idx


def open_search(library, emb):
    db = IndexDB(library, model_name=emb.name, pretrained=emb.pretrained, dim=emb.dim)
    s = SearchIndex()
    s.load(db)
    return db, s


def test_full_index_then_incremental(library, cache_dir):
    (library / "city/corrupt.jpg").write_bytes(b"this is not a jpeg at all")
    emb, idx = run_index(library, cache_dir)
    p = idx.progress
    assert p.phase == "done", p.message
    assert p.total == 8 and p.errors == 1          # 7 good images + 1 corrupt

    db, _ = open_search(library, emb)
    assert db.count() == 7 and db.error_count() == 1
    assert db.errors()[0]["rel_path"] == "city/corrupt.jpg"
    # thumbnails exist and are small JPEGs
    for img_id in range(1, 8):
        t = thumb_path(cache_dir, db.library_id, img_id)
        assert t.is_file()
        with Image.open(t) as im:
            assert max(im.size) <= 384
    # EXIF made it in
    row = db.conn.execute("SELECT * FROM images WHERE rel_path='trip/a_red1.jpg'").fetchone()
    assert row["taken_at"] == "2024-06-01T10:00:00" and row["camera"] == "Canon EOS R5"
    assert (row["width"], row["height"]) == (640, 480)
    db.close()

    # Second run: nothing to do (corrupt file is remembered, not retried).
    _, idx2 = run_index(library, cache_dir)
    assert idx2.progress.total == 0 and idx2.progress.unchanged == 7

    # New file -> only it is processed.
    make_jpeg(library / "new/n.jpg", (200, 0, 0))
    _, idx3 = run_index(library, cache_dir)
    assert idx3.progress.total == 1


def test_move_keeps_id_and_delete_removes(library, cache_dir):
    emb, _ = run_index(library, cache_dir)
    db, _ = open_search(library, emb)
    old_id = db.conn.execute("SELECT id FROM images WHERE rel_path='trip/a_red1.jpg'").fetchone()["id"]
    gone_id = db.conn.execute("SELECT id FROM images WHERE rel_path='city/b_blue1.jpg'").fetchone()["id"]
    lib_id = db.library_id
    db.close()

    (library / "moved").mkdir()
    shutil.move(library / "trip/a_red1.jpg", library / "moved/renamed.jpg")   # mtime is preserved by move
    os.remove(library / "city/b_blue1.jpg")
    _, idx = run_index(library, cache_dir)
    assert idx.progress.moved == 1 and idx.progress.deleted == 1 and idx.progress.total == 0

    db, _ = open_search(library, emb)
    row = db.conn.execute("SELECT id FROM images WHERE rel_path='moved/renamed.jpg'").fetchone()
    assert row["id"] == old_id                          # no re-embedding, same id
    assert db.conn.execute("SELECT 1 FROM images WHERE rel_path='city/b_blue1.jpg'").fetchone() is None
    assert not thumb_path(cache_dir, lib_id, gone_id).exists()
    db.close()


def test_refuses_to_wipe_index_when_scan_finds_nothing(library, cache_dir):
    run_index(library, cache_dir)
    for d in ("trip", "city"):
        shutil.rmtree(library / d)                      # simulates a half-mounted / emptied drive
    with pytest.raises(IndexingError, match="refusing"):
        run_index(library, cache_dir)
    emb = FakeEmbedder()
    db, _ = open_search(library, emb)
    assert db.count() == 7
    db.close()


def test_missing_folder_gives_clear_error(tmp_path, cache_dir):
    with pytest.raises(IndexingError, match="mounted"):
        Indexer(FakeEmbedder(), cache_dir).run(tmp_path / "nope")


def test_reset_rebuilds(library, cache_dir):
    emb, _ = run_index(library, cache_dir)
    _, idx = run_index(library, cache_dir, reset=True)
    assert idx.progress.total == 7


def test_modified_file_is_reindexed_in_place(library, cache_dir):
    emb, _ = run_index(library, cache_dir)
    db, s = open_search(library, emb)
    pos_before = s.search_vector(emb.encode_text(["red"])[0], k=1)[0]
    db.close()
    target = library / pos_before.rel_path
    make_jpeg(target, (0, 0, 230))                      # red image becomes blue
    run_index(library, cache_dir)
    db, s = open_search(library, emb)
    top_red = s.search_vector(emb.encode_text(["red"])[0], k=3)
    # 3 red images before, 2 after: the edited one must no longer be among the top 2 for "red"
    assert target.name not in [os.path.basename(h.rel_path) for h in top_red[:2]]
    row = db.conn.execute("SELECT id FROM images WHERE rel_path=?", (pos_before.rel_path,)).fetchone()
    assert row["id"] == pos_before.id                   # same id after in-place update
    db.close()


def test_search_ranking_and_filters(library, cache_dir):
    emb, _ = run_index(library, cache_dir)
    db, s = open_search(library, emb)
    q = emb.encode_text(["red"])[0]

    hits = s.search_vector(q, k=3)
    assert {os.path.basename(h.rel_path) for h in hits} == {"a_red1.jpg", "a_red2.jpg", "d_red3.png"}
    assert hits[0].score >= hits[1].score >= hits[2].score

    q_green = emb.encode_text(["green"])[0]
    assert all("green" in h.rel_path for h in s.search_vector(q_green, k=2))

    # filters
    camera = s.search_vector(q, k=50, filters=Filters(camera="canon"))
    assert {os.path.basename(h.rel_path) for h in camera} == {"a_red1.jpg", "a_red2.jpg"}
    dated = s.search_vector(q, k=50, filters=Filters(date_from="2024-06-02", date_to="2024-06-02"))
    assert [os.path.basename(h.rel_path) for h in dated] == ["a_red2.jpg"]      # end day is inclusive
    folder = s.search_vector(q, k=50, filters=Filters(folder="city"))
    assert all(h.rel_path.startswith("city/") for h in folder) and len(folder) == 4
    assert s.search_vector(q, k=50, filters=Filters(folder="cit")) == []         # prefix must be a whole folder

    # more-like-this excludes the source image itself
    src = hits[0]
    like = s.search_vector(s.vector_for(src.id), k=3, exclude_id=src.id)
    assert src.id not in [h.id for h in like]

    # per-folder cap
    capped = s.search_vector(q, k=10, per_folder_cap=1)
    folders = [h.rel_path.rsplit("/", 1)[0] for h in capped]
    assert len(folders) == len(set(folders))
    db.close()


def test_incremental_append(library, cache_dir):
    emb, _ = run_index(library, cache_dir)
    db, s = open_search(library, emb)
    n = len(s)
    make_jpeg(library / "late.jpg", (240, 5, 5))
    run_index(library, cache_dir)
    assert s.append_new(db) == 1 and len(s) == n + 1
    db.close()
