import threading

import numpy as np

import helpers
from conftest import make_jpeg
from imgsearch import indexer as indexer_mod
from imgsearch.db import IndexDB
from imgsearch.embedder import FakeEmbedder
from imgsearch.indexer import Indexer


def many_images(root, n):
    for i in range(n):
        make_jpeg(root / f"set{i % 3}/img{i:03d}.jpg", (200 - i, 10 + i, 30), size=(160, 120))


def count(root, emb):
    db = IndexDB(root, model_name=emb.name, pretrained=emb.pretrained, dim=emb.dim)
    c, e = db.count(), db.error_count()
    db.close()
    return c, e


def test_cancel_is_resumable(tmp_path):
    root, cache = tmp_path / "d", tmp_path / "c"
    many_images(root, 30)

    class CancellingEmbedder(FakeEmbedder):
        calls = 0

        def encode_images(self, pixels):
            CancellingEmbedder.calls += 1
            if CancellingEmbedder.calls == 2:
                idx.cancel()                      # user presses "Cancel" mid-run
            return super().encode_images(pixels)

    emb = CancellingEmbedder()
    idx = Indexer(emb, cache)
    idx.run(root)
    assert idx.progress.phase == "cancelled"
    done_so_far, _ = count(root, emb)
    assert 0 < done_so_far < 30                   # partial progress was committed

    idx2 = Indexer(FakeEmbedder(), cache)
    idx2.run(root)
    assert idx2.progress.phase == "done"
    assert idx2.progress.total == 30 - done_so_far   # resumed, nothing redone
    assert count(root, emb) == (30, 0)


def test_decoder_crash_is_isolated(tmp_path, monkeypatch):
    root, cache = tmp_path / "d", tmp_path / "c"
    many_images(root, 12)
    make_jpeg(root / "set0/boom.jpg", (5, 5, 5), size=(160, 120))
    monkeypatch.setattr(indexer_mod, "decode_one", helpers.crash_decode)

    emb = FakeEmbedder()
    idx = Indexer(emb, cache)
    idx.run(root)
    assert idx.progress.phase == "done", idx.progress.message
    good, bad = count(root, emb)
    assert (good, bad) == (12, 1)                 # every innocent file indexed, culprit recorded
    db = IndexDB(root, model_name=emb.name, pretrained=emb.pretrained, dim=emb.dim)
    assert "crashed" in db.errors()[0]["message"]
    db.close()


def test_progress_reports_speed_and_gpu_busy(tmp_path):
    root, cache = tmp_path / "d", tmp_path / "c"
    many_images(root, 20)
    idx = Indexer(FakeEmbedder(), cache)
    idx.run(root)
    p = idx.progress.public()
    assert p["done"] == p["total"] == 20 and p["eta_seconds"] == 0.0
    assert p["images_per_sec"] >= 0 and 0 <= p["gpu_busy_pct"] <= 100
    assert "_samples" not in p
