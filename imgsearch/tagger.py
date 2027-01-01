"""Vocabulary auto-tagging: stored image embeddings x tag text embeddings -> Finder tags.

No image is decoded and the GPU is only used to embed the (few) tag phrases: the image embeddings are
already in the index. The slow part is writing xattrs to the drive.

Pipeline:  parse_vocab -> tag_vectors -> select (scores, thresholds) -> build_report (dry run)
                                                         \\-> apply_plan (writes + manifest) / undo
"""

from __future__ import annotations

import html
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import finder_tags as ft
from .db import IndexDB
from .indexer import thumb_path
from .search import SearchIndex

DEFAULT_TEMPLATES = ("a photo of {}.", "{}")
CHUNK = 20000


# ------------------------------------------------------------------------------ vocabulary
@dataclass
class TagDef:
    name: str
    prompts: list[str]
    min_score: float | None = None        # per-tag override of Params.min_score


_THRESH = re.compile(r"\s@\s*([0-9]*\.?[0-9]+)\s*$")


def parse_vocab(text: str, templates: tuple[str, ...] = DEFAULT_TEMPLATES) -> list[TagDef]:
    """One tag per line:  ``name``  |  ``name = phrase | phrase``  |  ``name = phrase @ 0.27``.

    '#' starts a comment line. Without phrases the name is wrapped in `templates`.
    """
    tags: list[TagDef] = []
    seen: dict[str, int] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        min_score = None
        m = _THRESH.search(s)
        if m:
            min_score, s = float(m.group(1)), s[: m.start()].rstrip()
        raw_name, sep, phrases = s.partition("=")
        try:
            name = ft.validate_tag_name(raw_name)
        except ValueError as e:
            raise ValueError(f"vocabulary line {lineno}: {e}") from None
        if name.casefold() in seen:
            raise ValueError(f"vocabulary line {lineno}: '{name}' duplicates line {seen[name.casefold()]}")
        seen[name.casefold()] = lineno
        prompts = [p.strip() for p in phrases.split("|") if p.strip()] if sep else []
        if sep and not prompts:
            raise ValueError(f"vocabulary line {lineno}: '=' given but no phrases follow it")
        if not prompts:
            prompts = [t.replace("{}", name.lower()) for t in templates]
        tags.append(TagDef(name, prompts, min_score))
    if not tags:
        raise ValueError("vocabulary is empty")
    return tags


def tag_vectors(embedder, tags: list[TagDef]) -> np.ndarray:
    """One L2-normalised vector per tag: the mean of its phrase embeddings (the standard CLIP trick)."""
    flat: list[str] = []
    owner: list[int] = []
    for i, t in enumerate(tags):
        flat.extend(t.prompts)
        owner.extend([i] * len(t.prompts))
    enc = np.asarray(embedder.encode_text(flat), dtype=np.float32)
    owner_a = np.asarray(owner)
    out = np.stack([enc[owner_a == i].mean(axis=0) for i in range(len(tags))])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------ scoring
@dataclass
class Params:
    """A tag is given when the raw similarity is >= its floor (`min_score`, overridable per tag with
    `@ 0.27` in the vocabulary). That is the only gate by default.

    `z_min` is an optional extra gate (off by default): the image must also be that many standard
    deviations above the library average for the tag. It suits rare, distinctive tags but it systematically
    suppresses anything common (a tag that truly applies to 30% of the library almost never reaches z=2), so
    don't use it for things like people. `max_per_image` keeps the strongest tags, ranked by margin over each
    tag's own floor so common and rare tags compete fairly."""
    min_score: float = 0.20
    z_min: float | None = None
    max_per_image: int = 5


@dataclass
class Selection:
    rows: np.ndarray        # position in SearchIndex
    cols: np.ndarray        # tag index
    scores: np.ndarray
    z: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    thresholds: np.ndarray
    n_images: int


def select(index: SearchIndex, tags: list[TagDef], vecs: np.ndarray, params: Params) -> Selection:
    n, v = len(index), len(tags)
    if n == 0:
        raise ValueError("the index is empty; run `imgsearch clip-index` first")
    thr = np.array([t.min_score if t.min_score is not None else params.min_score for t in tags], np.float32)

    s1, s2 = np.zeros(v, np.float64), np.zeros(v, np.float64)           # pass 1: per-tag mean / std
    for a in range(0, n, CHUNK):
        s = index.mat[a:a + CHUNK] @ vecs.T
        s1 += s.sum(axis=0, dtype=np.float64)
        s2 += np.square(s, dtype=np.float64).sum(axis=0)
    mean = s1 / n
    std = np.maximum(np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0)), 1e-6)

    parts: list[tuple[np.ndarray, ...]] = []                            # pass 2: choose
    k = min(params.max_per_image, v) if params.max_per_image else 0
    for a in range(0, n, CHUNK):
        s = index.mat[a:a + CHUNK] @ vecs.T
        z = (s - mean) / std
        ok = s >= thr
        if params.z_min is not None:
            ok &= z >= params.z_min
        if k and k < v and ok.any():
            top = np.argpartition(-np.where(ok, s - thr, -np.inf), k - 1, axis=1)[:, :k]
            keep = np.zeros_like(ok)
            np.put_along_axis(keep, top, True, axis=1)
            ok &= keep
        r, c = np.nonzero(ok)
        parts.append((r + a, c, s[r, c], z[r, c]))
    cat = [np.concatenate(x) if parts else np.zeros(0) for x in zip(*parts)]
    return Selection(cat[0].astype(np.int64), cat[1].astype(np.int64), cat[2].astype(np.float32),
                     cat[3].astype(np.float32), mean, std, thr, n)


def plan_by_path(index: SearchIndex, tags: list[TagDef], sel: Selection) -> dict[str, list[tuple[str, float]]]:
    """rel_path -> [(tag, score)] strongest first."""
    plan: dict[str, list[tuple[str, float]]] = {}
    for r, c, s in zip(sel.rows.tolist(), sel.cols.tolist(), sel.scores.tolist()):
        plan.setdefault(index.paths[r], []).append((tags[c].name, s))
    for v in plan.values():
        v.sort(key=lambda x: -x[1])
    return plan


# ------------------------------------------------------------------------------ dry-run report
@dataclass
class TagReport:
    name: str
    count: int
    share: float
    threshold: float
    weakest: float | None
    just_in: list[tuple[int, float]] = field(default_factory=list)      # (row, score) weakest accepted
    just_out: list[tuple[int, float]] = field(default_factory=list)     # (row, score) strongest rejected


def build_report(index: SearchIndex, tags: list[TagDef], vecs: np.ndarray, sel: Selection,
                 show: int = 6) -> list[TagReport]:
    out = []
    for j, t in enumerate(tags):
        acc_rows = sel.rows[sel.cols == j]
        col = index.mat @ vecs[j]
        accepted = np.zeros(len(col), dtype=bool)
        accepted[acc_rows] = True
        ins = acc_rows[np.argsort(col[acc_rows])][:show]
        masked = np.where(accepted, -np.inf, col)
        m = min(show, int((~accepted).sum()))
        outs = np.argpartition(-masked, m - 1)[:m] if m else np.zeros(0, dtype=np.int64)
        outs = outs[np.argsort(-masked[outs])] if m else outs
        out.append(TagReport(
            t.name, int(len(acc_rows)), len(acc_rows) / max(len(col), 1), float(sel.thresholds[j]),
            float(col[acc_rows].min()) if len(acc_rows) else None,
            [(int(i), float(col[i])) for i in ins], [(int(i), float(col[i])) for i in outs],
        ))
    return out


def format_report(reports: list[TagReport], total_images: int, plan: dict) -> str:
    lines = [f"{'tag':<28}{'images':>9}{'share':>8}{'weakest hit':>13}"]
    notes = []
    for r in sorted(reports, key=lambda r: -r.count):
        weakest = f"{r.weakest:.3f}" if r.weakest is not None else "-"
        lines.append(f"{r.name:<28}{r.count:>9}{r.share:>7.1%}{weakest:>13}")
        if r.count == 0:
            notes.append(f"  '{r.name}': matches nothing. Fine if it is absent; otherwise lower its floor (min_score or `@`).")
        elif r.share > 0.4 and total_images >= 50:
            notes.append(f"  '{r.name}': covers {r.share:.0%} of the library, probably too broad. Raise its @threshold.")
    lines.append(f"\n{sum(len(v) for v in plan.values())} tag assignments on {len(plan)} of {total_images} images.")
    return "\n".join(lines + (["", "Check these:"] + notes if notes else []))


def report_html(path: Path, index: SearchIndex, reports: list[TagReport], library_id: str, cache_dir: Path) -> None:
    """Contact sheet of the borderline cases per tag: the quickest way to judge a threshold by eye."""
    def cell(row: int, score: float) -> str:
        image_id = int(index.ids[row])
        tp = thumb_path(cache_dir, library_id, image_id)
        img = f'<img src="{html.escape(tp.resolve().as_uri())}" loading="lazy">' if tp.is_file() else "<div class=x>no thumb</div>"
        return f'<figure>{img}<figcaption>{score:.3f}<br>{html.escape(index.paths[row])}</figcaption></figure>'

    body = []
    for r in sorted(reports, key=lambda r: -r.count):
        body.append(f"<h2>{html.escape(r.name)} <small>{r.count} images · floor {r.threshold:.2f}</small></h2>")
        body.append("<h3>Weakest accepted (should still be correct)</h3><div class=row>"
                    + "".join(cell(*c) for c in r.just_in) + "</div>")
        body.append("<h3>Strongest rejected (should be wrong or doubtful)</h3><div class=row>"
                    + "".join(cell(*c) for c in r.just_out) + "</div>")
    path.write_text(
        "<!doctype html><meta charset=utf-8><title>imgsearch tag preview</title><style>"
        "body{font:14px system-ui;margin:24px;max-width:1200px}small{color:#777;font-weight:400}"
        ".row{display:flex;gap:10px;flex-wrap:wrap}figure{margin:0;width:170px;font-size:11px;word-break:break-all}"
        "img{width:170px;height:130px;object-fit:cover;border-radius:6px;background:#eee}.x{height:130px;background:#eee}"
        "</style>" + "".join(body), encoding="utf-8")


# ------------------------------------------------------------------------------ applying
def safe_join(root: Path, rel: str) -> str:
    """The index sits on a removable drive and is untrusted: never write outside the chosen folder."""
    if os.path.isabs(rel) or ".." in Path(rel).parts:
        raise ft.TagError("unsafe path in index")
    full = os.path.normpath(os.path.join(root, rel))
    if not full.startswith(str(root) + os.sep):
        raise ft.TagError("unsafe path in index")
    if os.path.islink(full):
        raise ft.TagError("is a symlink (tag the original file instead)")
    if not os.path.realpath(full).startswith(os.path.realpath(root) + os.sep):
        raise ft.TagError("resolves outside the folder")
    return full


@dataclass
class ApplyResult:
    run_id: int = 0
    files_changed: int = 0
    tags_added: Counter = field(default_factory=Counter)
    already_present: int = 0                         # tag was already on the file: left alone, not claimed
    stale: list[str] = field(default_factory=list)   # changed since indexing: embedding no longer trustworthy
    missing: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        bits = [f"{self.files_changed} files tagged ({sum(self.tags_added.values())} tags added)"]
        if self.already_present:
            bits.append(f"{self.already_present} already had the tag (left untouched)")
        if self.stale:
            bits.append(f"{len(self.stale)} skipped: changed since indexing (re-run `clip-index`)")
        if self.missing:
            bits.append(f"{len(self.missing)} missing (drive unmounted or file moved?)")
        if self.failed:
            bits.append(f"{len(self.failed)} failed")
        return "; ".join(bits)


def apply_plan(
    db: IndexDB, root: Path, plan: dict[str, list[tuple[str, float]]], backend: ft.XattrBackend, *,
    vocab: str = "", params: str = "", workers: int = 8, batch: int = 512,
    progress: Callable[[int, int], None] | None = None,
) -> ApplyResult:
    """Order per batch: read current tags -> record in manifest + commit -> write. A crash can therefore
    leave a manifest row without a tag (harmless; undo just drops it) but never a tag we cannot undo."""
    root = Path(root).resolve()
    res = ApplyResult(run_id=db.create_tag_run(vocab, params))
    known = db.known_files()
    paths = sorted(plan)

    def prepare(rel: str):
        try:
            full = safe_join(root, rel)
            meta = known.get(rel)
            if meta is None:
                return rel, "failed", "not in index"
            st = os.stat(full)
            if st.st_size != meta[1] or st.st_mtime_ns != meta[2]:
                return rel, "stale", None
            _, added = ft.merge_entries(ft.read_tags(backend, full), [t for t, _ in plan[rel]])
            return rel, "ok", (full, added)
        except FileNotFoundError:
            return rel, "missing", None
        except (ft.TagError, OSError, ValueError) as e:
            return rel, "failed", str(e)

    def write(item):
        rel, full, added = item
        try:
            return rel, ft.add_tags(backend, full, added), None
        except (ft.TagError, OSError, ValueError) as e:
            return rel, [], str(e)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for b in range(0, len(paths), batch):
            chunk = paths[b:b + batch]
            todo, intended = [], []
            for rel, status, payload in pool.map(prepare, chunk):
                if status == "ok":
                    full, added = payload
                    res.already_present += len(plan[rel]) - len(added)
                    if added:
                        cf = {a.casefold() for a in added}
                        todo.append((rel, full, added))
                        intended += [(rel, t, s) for t, s in plan[rel] if t.casefold() in cf]
                elif status == "stale":
                    res.stale.append(rel)
                elif status == "missing":
                    res.missing.append(rel)
                else:
                    res.failed[rel] = payload
            db.record_tags(res.run_id, intended)
            db.commit()                                             # manifest is durable before any write
            drop: list[tuple[str, str]] = []
            for rel, added_now, err in pool.map(write, todo):
                want = {t for r, t, _ in intended if r == rel} if err else None
                if err:
                    res.failed[rel] = err
                    drop += [(rel, t) for t in want]
                    continue
                got = {a.casefold() for a in added_now}
                drop += [(r, t) for r, t, _ in intended if r == rel and t.casefold() not in got]
                if added_now:
                    res.files_changed += 1
                    res.tags_added.update(added_now)
            if drop:
                db.drop_tag_rows(drop)
            db.commit()
            if progress:
                progress(min(b + batch, len(paths)), len(paths))
    return res


# ------------------------------------------------------------------------------ undo
@dataclass
class UndoResult:
    files_changed: int = 0
    tags_removed: int = 0
    already_gone: int = 0                            # the user already removed the tag themselves
    missing: list[str] = field(default_factory=list)  # file not at its recorded path: manifest kept
    failed: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        s = f"{self.tags_removed} tags removed from {self.files_changed} files"
        if self.already_gone:
            s += f"; {self.already_gone} entries were already gone"
        if self.missing:
            s += (f"; {len(self.missing)} files not found at their recorded path (moved or drive issue?) "
                  f"- kept in the manifest; re-run `clip-index` then undo again")
        if self.failed:
            s += f"; {len(self.failed)} failed (kept in the manifest, retry later)"
        return s


def undo(db: IndexDB, root: Path, backend: ft.XattrBackend, *, run_id: int | None = None,
         tag: str | None = None, workers: int = 8) -> UndoResult:
    """Remove only tags recorded in the manifest. The user's own tags are never touched."""
    root = Path(root).resolve()
    by_path: dict[str, list[str]] = {}
    for r in db.tag_rows(run_id, tag):
        by_path.setdefault(r["rel_path"], []).append(r["tag"])
    res = UndoResult()

    def work(item):
        rel, names = item
        try:
            full = safe_join(root, rel)
            return rel, names, ft.remove_tags(backend, full, names), None
        except FileNotFoundError:
            # Do NOT drop the record: the file may just have been moved/renamed and still carry our tags.
            # (When the index sees the file is truly deleted, db.delete_paths clears its rows.)
            return rel, names, None, "MISSING"
        except (ft.TagError, OSError, ValueError) as e:
            return rel, names, None, str(e)

    drop: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rel, names, removed, err in pool.map(work, sorted(by_path.items())):
            if err == "MISSING":
                res.missing.append(rel)
                continue
            if err is not None:
                res.failed[rel] = err
                continue
            drop += [(rel, n) for n in names]
            if removed:
                res.files_changed += 1
                res.tags_removed += len(removed)
            res.already_gone += len(names) - len(removed)
    db.drop_tag_rows(drop)
    db.commit()
    return res


def params_json(p: Params) -> str:
    return json.dumps(asdict(p))
