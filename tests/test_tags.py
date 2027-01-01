"""Finder tags: xattr codec, manifest, apply/undo safety, and the CLI. Uses an in-memory xattr store,
so these run on any OS; real Finder/Spotlight behaviour is checked on the Mac with `tags selftest`."""

import os
import plistlib
import shutil
import sys

import pytest

from imgsearch import finder_tags as ft
from imgsearch import tagger
from imgsearch.cli import main
from imgsearch.db import IndexDB
from imgsearch.embedder import FakeEmbedder
from imgsearch.finder_tags import MemoryXattr, TAG_XATTR
from imgsearch.indexer import Indexer
from imgsearch.search import SearchIndex

VOCAB = "red = red\ngreen = green\nblue = blue\n"
PARAMS = tagger.Params(min_score=0.5, z_min=0.0, max_per_image=3)
REDS = ["city/d_red3.png", "trip/a_red1.jpg", "trip/a_red2.jpg"]


# ----------------------------------------------------------------------------- helpers
def make_entries(*names):
    return plistlib.dumps(list(names), fmt=plistlib.FMT_BINARY)


def indexed(library, cache_dir):
    emb = FakeEmbedder()
    Indexer(emb, cache_dir).run(library)
    db = IndexDB(library, model_name=emb.name, pretrained=emb.pretrained, dim=emb.dim)
    index = SearchIndex()
    index.load(db)
    return emb, db, index


def plan_for(emb, index, vocab=VOCAB, params=PARAMS):
    tags = tagger.parse_vocab(vocab)
    vecs = tagger.tag_vectors(emb, tags)
    sel = tagger.select(index, tags, vecs, params)
    return tagger.plan_by_path(index, tags, sel)


def full(library, rel):
    return os.path.join(str(library.resolve()), rel)


def names_on(backend, library, rel):
    return [ft.entry_name(e) for e in ft.read_tags(backend, full(library, rel))]


# ----------------------------------------------------------------------------- codec
def test_merge_keeps_existing_verbatim_and_is_case_insensitive():
    new, added = ft.merge_entries(["Red\n6", "Holiday"], ["red", "Beach", "beach", "HOLIDAY"])
    assert new == ["Red\n6", "Holiday", "Beach"]          # colour suffix kept, no duplicates
    assert added == ["Beach"]


def test_strip_removes_any_colour_variant_only_for_named_tags():
    new, removed = ft.strip_entries(["Beach\n4", "Holiday"], ["beach"])
    assert new == ["Holiday"] and removed == ["Beach"]


@pytest.mark.parametrize("bad", ["", "   ", "a\nb", "a,b", "x" * 101, "tab\there"])
def test_validate_rejects_names_that_would_corrupt_or_split(bad):
    with pytest.raises(ValueError):
        ft.validate_tag_name(bad)


def test_validate_normalises_whitespace():
    assert ft.validate_tag_name("  golden   hour ") == "golden hour"


def test_unreadable_existing_data_is_left_alone(tmp_path):
    f = tmp_path / "x.jpg"
    f.write_bytes(b"x")
    be = MemoryXattr()
    be.set(str(f), TAG_XATTR, b"not a plist")
    with pytest.raises(ft.TagError):
        ft.add_tags(be, str(f), ["Beach"])
    assert be.get(str(f), TAG_XATTR) == b"not a plist"          # untouched
    be.set(str(f), TAG_XATTR, plistlib.dumps({"a": 1}, fmt=plistlib.FMT_BINARY))
    with pytest.raises(ft.TagError):                              # valid plist, wrong shape
        ft.add_tags(be, str(f), ["Beach"])


def test_removing_last_tag_removes_the_attribute(tmp_path):
    f = tmp_path / "x.jpg"
    f.write_bytes(b"x")
    be = MemoryXattr()
    ft.add_tags(be, str(f), ["Beach"])
    assert be.get(str(f), TAG_XATTR) is not None
    ft.remove_tags(be, str(f), ["Beach"])
    assert be.get(str(f), TAG_XATTR) is None


def test_selftest_passes_and_cleans_up(tmp_path):
    result = ft.selftest(MemoryXattr(), str(tmp_path))
    assert result["ok"], result
    assert list(tmp_path.iterdir()) == []                         # scratch file removed


# ----------------------------------------------------------------------------- vocabulary
def test_parse_vocab_forms_and_errors():
    tags = tagger.parse_vocab("# comment\nbeach\nsunset = golden hour | sun going down @ 0.27\n")
    assert [t.name for t in tags] == ["beach", "sunset"]
    assert tags[0].prompts == ["a photo of beach.", "beach"]
    assert tags[1].prompts == ["golden hour", "sun going down"] and tags[1].min_score == 0.27
    with pytest.raises(ValueError, match="duplicates"):
        tagger.parse_vocab("Beach\nbeach\n")
    with pytest.raises(ValueError, match="no phrases"):
        tagger.parse_vocab("beach =\n")
    with pytest.raises(ValueError, match="comma"):
        tagger.parse_vocab("a,b\n")
    with pytest.raises(ValueError, match="empty"):
        tagger.parse_vocab("# only comments\n")


def test_select_tags_the_right_images(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    plan = plan_for(emb, index)
    got = {rel: [t for t, _ in v] for rel, v in plan.items()}
    assert {r for r, t in got.items() if "red" in t} == set(REDS)
    assert {r for r, t in got.items() if "green" in t} == {"city/b_green2.jpg", "trip/a_green1.jpg"}
    assert {r for r, t in got.items() if "blue" in t} == {"city/b_blue1.jpg", "city/deep/c_blue2.jpg"}
    db.close()


def test_common_concepts_are_tagged_by_default_but_suppressed_by_a_strict_z_gate(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    tags = tagger.parse_vocab("red = red\n")
    vecs = tagger.tag_vectors(emb, tags)

    def reds(params):
        sel = tagger.select(index, tags, vecs, params)
        return sorted(index.paths[r] for r in sel.rows)

    # 3 of the 7 images are red (43% of the library): the default must tag all of them ...
    assert reds(tagger.Params(min_score=0.5)) == REDS
    assert tagger.Params().z_min is None
    # ... whereas a z>=2 gate rejects every one of them, which was the old default's failure mode.
    assert reds(tagger.Params(min_score=0.5, z_min=2.0)) == []
    db.close()


def test_cap_ranks_by_margin_over_floor_not_by_rarity():
    """One image matches a common tag (A) and a rare tag (B). B is 'more unusual' (higher z) but A clears
    its floor by more. With a cap of 1 the common tag must win, or common concepts lose every contest."""
    import numpy as np

    class Idx:                                            # just what select() needs: .mat and len()
        def __init__(self, mat):
            self.mat = mat

        def __len__(self):
            return len(self.mat)

    rng = np.random.default_rng(1)
    mat = np.stack([rng.normal(0.28, 0.02, 200), rng.normal(0.05, 0.03, 200)], axis=1).astype(np.float32)
    mat[0] = [0.30, 0.25]                                 # A: margin 0.10 but z~1; B: margin 0.05 but z~6
    tags = [tagger.TagDef("common", ["x"]), tagger.TagDef("rare", ["y"])]
    vecs = np.eye(2, dtype=np.float32)                    # scores == the matrix columns

    sel = tagger.select(Idx(mat), tags, vecs, tagger.Params(min_score=0.20, max_per_image=1))
    row0 = [tags[c].name for r, c in zip(sel.rows, sel.cols) if r == 0]
    assert row0 == ["common"]
    assert sel.z[(sel.rows == 0)][0] < 2                 # confirms the scenario: rarity ranking would pick 'rare'


# ----------------------------------------------------------------------------- apply / undo
def test_apply_writes_tags_and_records_only_what_it_added(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    # The user already tagged one red photo "Red" (coloured) and another "Holiday".
    be.set(full(library, "trip/a_red1.jpg"), TAG_XATTR, make_entries("Red\n6"))
    be.set(full(library, "trip/a_red2.jpg"), TAG_XATTR, make_entries("Holiday"))

    res = tagger.apply_plan(db, library, plan_for(emb, index), be)

    assert not res.failed and not res.stale and not res.missing
    assert res.already_present == 1                               # a_red1 already had Red
    assert names_on(be, library, "trip/a_red1.jpg") == ["Red"]    # untouched, colour suffix intact
    assert be.get(full(library, "trip/a_red1.jpg"), TAG_XATTR) == make_entries("Red\n6")
    assert names_on(be, library, "trip/a_red2.jpg") == ["Holiday", "red"]
    manifest = {(r["rel_path"], r["tag"]) for r in db.tag_rows()}
    assert ("trip/a_red1.jpg", "red") not in manifest             # not ours: never claimed
    assert ("trip/a_red2.jpg", "red") in manifest
    assert len(manifest) == sum(res.tags_added.values())            # manifest == exactly what we wrote
    db.close()


def test_partial_overlap_claims_only_the_tags_we_added(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    rel = "trip/a_red1.jpg"
    be.set(full(library, rel), TAG_XATTR, make_entries("Red\n6"))        # user's own coloured tag
    plan = {rel: [("red", 0.9), ("sunny", 0.8)]}                        # we want both; one is already there

    res = tagger.apply_plan(db, library, plan, be)

    assert res.already_present == 1
    assert [r["tag"] for r in db.tag_rows()] == ["sunny"]               # 'red' is the user's, never claimed
    tagger.undo(db, library, be)
    assert be.get(full(library, rel), TAG_XATTR) == make_entries("Red\n6")   # still exactly as the user had it
    db.close()


class Crash(Exception):
    pass


class CrashOnWrite(MemoryXattr):
    """Simulates the process dying (power cut, drive yanked) after the manifest commit, before any write."""

    def set(self, path, name, value):
        raise Crash("simulated crash")


def test_crash_between_manifest_and_write_never_leaves_a_claim_on_users_tags(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = CrashOnWrite()
    rel = "trip/a_red1.jpg"
    MemoryXattr.set(be, full(library, rel), TAG_XATTR, make_entries("Red\n6"))   # user's own tag
    with pytest.raises(Crash):
        tagger.apply_plan(db, library, {rel: [("red", 0.9), ("sunny", 0.8)]}, be)

    db.close()
    db = IndexDB.open_existing(library)                                  # what a later session would see
    # The manifest may list 'sunny' (never written: harmless, undo just drops it) but must NEVER list the
    # user's own 'red', or undo would strip a tag the user put there.
    assert [r["tag"] for r in db.tag_rows()] == ["sunny"]
    be2 = MemoryXattr()
    be2.data = be.data
    tagger.undo(db, library, be2)
    assert be2.get(full(library, rel), TAG_XATTR) == make_entries("Red\n6")
    db.close()


def test_undo_removes_only_our_tags(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    be.set(full(library, "trip/a_red1.jpg"), TAG_XATTR, make_entries("Red\n6"))
    be.set(full(library, "trip/a_red2.jpg"), TAG_XATTR, make_entries("Holiday"))
    tagger.apply_plan(db, library, plan_for(emb, index), be)

    res = tagger.undo(db, library, be, run_id=None, tag=None)

    assert not res.failed and not res.missing
    assert be.get(full(library, "trip/a_red1.jpg"), TAG_XATTR) == make_entries("Red\n6")   # user's own
    assert names_on(be, library, "trip/a_red2.jpg") == ["Holiday"]
    for rel in ("trip/a_green1.jpg", "city/b_blue1.jpg"):
        assert be.get(full(library, rel), TAG_XATTR) is None      # attribute gone entirely
    assert db.tag_rows() == []
    db.close()


def test_undo_by_run_and_by_tag(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    r1 = tagger.apply_plan(db, library, plan_for(emb, index, "red = red\n"), be)
    r2 = tagger.apply_plan(db, library, plan_for(emb, index, "green = green\n"), be)
    assert r1.run_id != r2.run_id

    tagger.undo(db, library, be, run_id=r1.run_id)
    assert {r["tag"] for r in db.tag_rows()} == {"green"}
    assert names_on(be, library, "trip/a_red1.jpg") == []
    tagger.undo(db, library, be, tag="GREEN")                     # case-insensitive
    assert db.tag_rows() == []
    db.close()


def test_apply_is_idempotent(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be, plan = MemoryXattr(), plan_for(emb, index)
    tagger.apply_plan(db, library, plan, be)
    writes = be.writes
    res = tagger.apply_plan(db, library, plan, be)
    assert be.writes == writes and res.files_changed == 0         # nothing rewritten
    db.close()


def test_failed_write_leaves_no_orphan_manifest_row(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    be.read_only.add(full(library, "trip/a_red2.jpg"))
    res = tagger.apply_plan(db, library, plan_for(emb, index), be)
    assert "trip/a_red2.jpg" in res.failed
    assert db.tag_rows(tag="red") and "trip/a_red2.jpg" not in {r["rel_path"] for r in db.tag_rows()}
    assert names_on(be, library, "trip/a_red1.jpg") == ["red"]    # the others still succeeded
    db.close()


def test_changed_file_is_skipped_not_tagged(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    plan = plan_for(emb, index)
    with open(library / "trip/a_red1.jpg", "ab") as f:            # edited after indexing
        f.write(b"more")
    be = MemoryXattr()
    res = tagger.apply_plan(db, library, plan, be)
    assert res.stale == ["trip/a_red1.jpg"]
    assert names_on(be, library, "trip/a_red1.jpg") == []
    db.close()


def test_missing_file_is_reported_and_undo_keeps_its_record(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    tagger.apply_plan(db, library, plan_for(emb, index, "red = red\n"), be)
    (library / "moved").mkdir()
    shutil.move(library / "trip/a_red1.jpg", library / "moved/a_red1.jpg")   # moved, not yet re-indexed

    res = tagger.undo(db, library, be)
    assert res.missing == ["trip/a_red1.jpg"]
    assert [r["rel_path"] for r in db.tag_rows()] == ["trip/a_red1.jpg"]    # kept so a later undo can finish
    db.close()


def test_unsafe_paths_from_an_untrusted_index_are_refused(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    outside = library.parent / "outside.jpg"
    outside.write_bytes(b"x")
    be = MemoryXattr()
    res = tagger.apply_plan(db, library, {"../outside.jpg": [("red", 1.0)], "/etc/passwd": [("red", 1.0)]}, be)
    assert set(res.failed) == {"../outside.jpg", "/etc/passwd"}
    assert be.get(str(outside), TAG_XATTR) is None
    db.close()


def test_symlinks_are_never_followed(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    target = library.parent / "elsewhere.jpg"
    target.write_bytes(b"x")
    os.symlink(target, library / "trip/a_red1.jpg.link")
    with pytest.raises(ft.TagError):
        tagger.safe_join(library.resolve(), "trip/a_red1.jpg.link")
    db.close()


# ----------------------------------------------------------------------------- manifest lifecycle
def test_manifest_follows_moves_and_clears_on_delete_and_survives_reset(library, cache_dir):
    emb, db, index = indexed(library, cache_dir)
    be = MemoryXattr()
    tagger.apply_plan(db, library, plan_for(emb, index, "red = red\n"), be)

    db.rename_path("trip/a_red1.jpg", "moved/a_red1.jpg")
    paths = {r["rel_path"] for r in db.tag_rows()}
    assert "moved/a_red1.jpg" in paths and "trip/a_red1.jpg" not in paths

    db.delete_paths(["trip/a_red2.jpg"])
    assert "trip/a_red2.jpg" not in {r["rel_path"] for r in db.tag_rows()}

    before = len(db.tag_rows())
    db.reset()                                                    # e.g. switching model: tags are still on the files
    assert len(db.tag_rows()) == before
    db.close()


def test_open_existing_never_creates_an_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        IndexDB.open_existing(tmp_path)
    assert not (tmp_path / ".imgsearch").exists()


def test_old_index_gains_tag_tables(tmp_path):
    import sqlite3
    root = tmp_path / "lib"
    (root / ".imgsearch").mkdir(parents=True)
    c = sqlite3.connect(root / ".imgsearch" / "index.sqlite")
    c.executescript("""CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES('model_name','m'),('pretrained','p'),('schema_version','1'),('library_id','abc');""")
    c.commit()
    c.close()
    db = IndexDB.open_existing(root)
    assert db.tag_counts() == [] and db.get_meta("schema_version") == "2"
    db.close()


# ----------------------------------------------------------------------------- CLI end to end
def test_cli_preview_apply_status_undo(library, cache_dir, tmp_path, monkeypatch, capsys):
    be = MemoryXattr()
    monkeypatch.setattr(ft, "default_backend", lambda: be)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(VOCAB)
    common = ["--embedder", "fake", "--cache-dir", str(cache_dir)]
    tag_opts = [str(library), "--vocab", str(vocab), "--min-score", "0.5", "--z-min", "0",
                "--max-per-image", "3", *common]

    assert main(["clip-index", str(library), *common]) == 0

    assert main(["tags", "preview", *tag_opts, "--html", str(tmp_path / "p.html")]) == 0
    assert be.writes == 0 and (tmp_path / "p.html").is_file()    # a dry run writes nothing
    assert "Dry run only" in capsys.readouterr().out

    assert main(["tags", "apply", *tag_opts]) == 1               # no tty, no --yes: refuses
    assert be.writes == 0

    assert main(["tags", "apply", *tag_opts, "--yes"]) == 0
    assert names_on(be, library, "trip/a_red1.jpg") == ["red"]

    assert main(["tags", "status", str(library)]) == 0
    out = capsys.readouterr().out
    assert "red" in out and "run 1" in out

    assert main(["tags", "undo", str(library), "--run", "1", "--yes"]) == 0
    assert names_on(be, library, "trip/a_red1.jpg") == []
    assert main(["tags", "undo", str(library), "--all", "--yes"]) == 0
    assert "Nothing to undo" in capsys.readouterr().out


def test_cli_refuses_when_there_is_no_index_and_does_not_create_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ft, "default_backend", lambda: MemoryXattr())
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["tags", "status", str(empty)]) == 1
    assert "No index found" in capsys.readouterr().err
    assert not (empty / ".imgsearch").exists()


@pytest.mark.skipif(sys.platform == "darwin", reason="on a Mac the real xattr backend is available")
def test_cli_tags_unavailable_off_macos(library, capsys):
    # default_backend() is the real one here (Linux): must fail clearly, not crash or silently skip.
    assert main(["tags", "undo", str(library), "--all", "--yes"]) == 2
    assert "macOS" in capsys.readouterr().err
