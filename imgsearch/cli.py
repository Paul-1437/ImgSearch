"""Search local photos with MobileCLIP or a vision model, manage Finder tags and publish Spotlight keywords."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path


def _embedder_factory(args):
    from .embedder import make_embedder

    if args.embedder == "fake":
        return lambda: make_embedder("fake")
    return lambda: make_embedder("mobileclip", device=args.device, dtype=args.dtype)


def _load_or_report(args):
    """Load the embedder; on failure print one clear line and return None (never a traceback)."""
    from .embedder import GpuUnavailable, MissingDependency

    try:
        return _embedder_factory(args)()
    except GpuUnavailable as e:
        print(f"GPU ERROR: {e}", file=sys.stderr)
    except MissingDependency as e:
        print(f"SETUP ERROR: {e}", file=sys.stderr)
    except Exception as e:
        print(f"MODEL ERROR: {type(e).__name__}: {e}", file=sys.stderr)
    return None


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--embedder", choices=["mobileclip", "fake"], default="mobileclip",
                   help="'fake' = tiny colour-based stand-in for trying things without the model")
    p.add_argument("--device", choices=["mps", "cpu"], default="mps",
                   help="'mps' fails loudly if the GPU is unavailable; 'cpu' must be requested explicitly")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16", help="model precision (default float16)")
    p.add_argument("--cache-dir", type=Path, default=None, help="thumbnail cache (default: internal disk)")


def cmd_serve(args) -> int:
    import uvicorn

    from .server import Backend, create_app

    backend = Backend(_embedder_factory(args), args.cache_dir)
    app = create_app(backend, args.token)
    backend.load_embedder_async()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", args.port))        # loopback only; port 0 = pick a free one
    port = sock.getsockname()[1]
    # One machine-readable line for the parent app; poll GET /health until it answers.
    print("IMGSEARCH_LISTENING " + json.dumps({"host": "127.0.0.1", "port": port, "token": app.state.token}),
          flush=True)
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
    return 0


def cmd_index(args) -> int:
    from .indexer import Indexer, IndexingError

    embedder = _load_or_report(args)
    if embedder is None:
        return 2
    print(json.dumps(embedder.diagnostics(), indent=2))
    indexer = Indexer(embedder, args.cache_dir)

    import threading

    result: dict = {}

    def work() -> None:
        try:
            indexer.run(args.path, reset=args.reset)
        except IndexingError as e:
            result["error"] = str(e)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        while t.is_alive():
            p = indexer.progress
            eta = f"{p.eta_seconds / 60:.1f} min" if p.eta_seconds else "?"
            print(f"\r[{p.phase}] {p.done}/{p.total} (found {p.found}, errors {p.errors}) "
                  f"{p.images_per_sec:.1f} img/s, GPU busy {p.gpu_busy_pct:.0f}%, ETA {eta}   ",
                  end="", file=sys.stderr, flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nCancelling (progress is saved; re-run to resume)...", file=sys.stderr)
        indexer.cancel()
    t.join()
    print(file=sys.stderr)
    if "error" in result:
        print(f"ERROR: {result['error']}", file=sys.stderr)
        return 1
    print(indexer.progress.message)
    return 0


def cmd_search(args) -> int:
    from .db import IndexDB
    from .search import Filters, SearchIndex

    embedder = _load_or_report(args)
    if embedder is None:
        return 2
    db = IndexDB(args.path, model_name=embedder.name, pretrained=embedder.pretrained, dim=embedder.dim)
    index = SearchIndex()
    index.load(db)
    t0 = time.perf_counter()
    q = embedder.encode_text([args.query])[0]
    hits = index.search_vector(q, args.k, Filters(args.date_from, args.date_to, args.camera, args.folder),
                               args.per_folder_cap)
    took = (time.perf_counter() - t0) * 1000
    for h in hits:
        print(f"{h.score:.3f}  {h.rel_path}")
    print(f"-- {len(hits)} results from {len(index)} images in {took:.0f} ms", file=sys.stderr)
    return 0


def cmd_selftest(args) -> int:
    embedder = _load_or_report(args)
    if embedder is None:
        return 2
    print(json.dumps(embedder.diagnostics(), indent=2))
    return 0


# ----------------------------------------------------------------------------- Finder tags
def _tag_backend():
    """The xattr backend, or None after printing why Finder tags can't be used on this machine."""
    from . import finder_tags as ft

    try:
        return ft.default_backend()
    except ft.TagError as e:
        print(f"TAG ERROR: {e}", file=sys.stderr)
        return None


def _open_tag_db(path: Path, embedder=None):
    """Open the library index. With an embedder, refuse an index built by a different model."""
    from .db import IndexDB, ModelMismatch

    try:
        if embedder is None:
            return IndexDB.open_existing(path)
        from . import config
        if not (config.index_dir(path) / config.INDEX_FILENAME).is_file():
            raise FileNotFoundError(f"No index found in {path} (run `imgsearch clip-index` first)")
        return IndexDB(path, model_name=embedder.name, pretrained=embedder.pretrained, dim=embedder.dim)
    except (FileNotFoundError, ModelMismatch) as e:
        print(f"INDEX ERROR: {e}", file=sys.stderr)
    except OSError as e:
        print(f"INDEX ERROR: cannot open the index in {path}: {e}", file=sys.stderr)
    return None


def _tag_selection(args):
    """Shared by `preview` and `apply`: vocabulary -> scores -> plan. Returns a dict, or None after an error."""
    from . import tagger
    from .search import SearchIndex

    try:
        tags = tagger.parse_vocab(args.vocab.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"VOCAB ERROR: {e}", file=sys.stderr)
        return None
    embedder = _load_or_report(args)
    if embedder is None:
        return None
    db = _open_tag_db(args.path, embedder)
    if db is None:
        return None
    index = SearchIndex()
    index.load(db)
    params = tagger.Params(args.min_score, args.z_min, args.max_per_image)
    try:
        vecs = tagger.tag_vectors(embedder, tags)
        sel = tagger.select(index, tags, vecs, params)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        db.close()
        return None
    plan = tagger.plan_by_path(index, tags, sel)
    return {"db": db, "index": index, "tags": tags, "vecs": vecs, "sel": sel, "plan": plan, "params": params}


def cmd_tags_selftest(args) -> int:
    from . import finder_tags as ft

    backend = _tag_backend()
    if backend is None:
        return 2
    db = _open_tag_db(args.path)
    if db is None:
        return 1
    try:
        result = ft.selftest(backend, str(db.root))
    finally:
        db.close()
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        print("TAG ERROR: the extended-attribute round trip failed on this drive (see 'checks'/'error'). "
              "Nothing was changed on your photos. Is the volume APFS/HFS+ and writable?", file=sys.stderr)
        return 1
    if result.get("spotlight_enabled") is False:
        print("WARNING: Spotlight indexing looks off for this volume. Tags will be written, but Finder's "
              "tag search and sidebar rely on Spotlight, so they won't find them until it is on "
              "(System Settings > Siri & Spotlight, or `sudo mdutil -i on <volume>`).", file=sys.stderr)
    return 0


def cmd_tags_preview(args) -> int:
    """Dry run: nothing is written to any file."""
    from . import config, tagger

    s = _tag_selection(args)
    if s is None:
        return 2
    try:
        reports = tagger.build_report(s["index"], s["tags"], s["vecs"], s["sel"])
        print(tagger.format_report(reports, len(s["index"]), s["plan"]))
        if args.html:
            cache = args.cache_dir or config.default_cache_dir()
            tagger.report_html(args.html, s["index"], reports, s["db"].library_id, cache)
            print(f"\nContact sheet of borderline cases: {args.html}")
        print("\nDry run only: no file was changed. Apply with `imgsearch tags apply` and the same options.")
    finally:
        s["db"].close()
    return 0


def cmd_tags_apply(args) -> int:
    from . import tagger

    backend = _tag_backend()
    if backend is None:
        return 2
    s = _tag_selection(args)
    if s is None:
        return 2
    db, plan = s["db"], s["plan"]
    try:
        n_tags = sum(len(v) for v in plan.values())
        if not plan:
            print("Nothing to tag with these settings.")
            return 0
        print(f"{n_tags} tag assignments on {len(plan)} of {len(s['index'])} images.")
        if not args.yes:
            if not sys.stdin.isatty():
                print("ERROR: refusing to modify files without confirmation; pass --yes.", file=sys.stderr)
                return 1
            if input(f"Write these Finder tags onto {len(plan)} files in {args.path}? [y/N] ").strip().lower() != "y":
                print("Cancelled; nothing was changed.")
                return 0

        def progress(done: int, total: int) -> None:
            print(f"\r{done}/{total} files", end="", file=sys.stderr, flush=True)

        res = tagger.apply_plan(db, Path(args.path).resolve(), plan, backend, vocab=args.vocab.name,
                                params=tagger.params_json(s["params"]), progress=progress)
        print(file=sys.stderr)
        print(res.summary())
        print(f"Recorded as run {res.run_id}. Undo with: imgsearch tags undo {args.path} --run {res.run_id}")
        for rel, why in list(res.failed.items())[:10]:
            print(f"  failed: {rel}: {why}", file=sys.stderr)
        return 1 if res.failed else 0
    finally:
        db.close()


def cmd_tags_status(args) -> int:
    db = _open_tag_db(args.path)
    if db is None:
        return 1
    try:
        counts, runs = db.tag_counts(), db.tag_run_list()
        if not counts:
            print("No tags recorded by imgsearch in this library.")
            return 0
        print(f"{'tag':<28}{'files':>8}")
        for r in counts:
            print(f"{r['tag']:<28}{r['n']:>8}")
        print("\nruns:")
        for r in runs:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started_at"]))
            print(f"  run {r['id']:<4} {when}  {r['n']:>7} tags  vocab={r['vocab'] or '-'}")
    finally:
        db.close()
    return 0


def cmd_tags_undo(args) -> int:
    from . import tagger

    backend = _tag_backend()
    if backend is None:
        return 2
    db = _open_tag_db(args.path)
    if db is None:
        return 1
    try:
        rows = db.tag_rows(args.run, args.tag)
        if not rows:
            print("Nothing to undo: no matching tags are recorded.")
            return 0
        what = f"run {args.run}" if args.run is not None else f"tag '{args.tag}'" if args.tag else "everything imgsearch tagged"
        print(f"This removes {len(rows)} tags recorded for {what}. Tags you added yourself are never touched.")
        if not args.yes:
            if not sys.stdin.isatty():
                print("ERROR: refusing to modify files without confirmation; pass --yes.", file=sys.stderr)
                return 1
            if input("Continue? [y/N] ").strip().lower() != "y":
                print("Cancelled; nothing was changed.")
                return 0
        res = tagger.undo(db, Path(args.path).resolve(), backend, run_id=args.run, tag=args.tag)
        print(res.summary())
        for rel, why in list(res.failed.items())[:10]:
            print(f"  failed: {rel}: {why}", file=sys.stderr)
        return 1 if res.failed else 0
    finally:
        db.close()


def _add_tagging_args(p: argparse.ArgumentParser) -> None:
    from .tagger import Params

    p.add_argument("path", type=Path, help="photo library directory")
    p.add_argument("--vocab", type=Path, required=True,
                   help="text file, one tag per line: 'name', 'name = phrase | phrase', optional '@ 0.27' floor")
    p.add_argument("--min-score", type=float, default=Params.min_score, help="absolute similarity floor")
    p.add_argument("--z-min", type=float, default=Params.z_min,
                   help="optional extra gate: std-devs above the library average. Off by default; "
                        "it suppresses common tags (people, outdoors), so only use it for rare ones")
    p.add_argument("--max-per-image", type=int, default=Params.max_per_image, help="maximum tags per photo")
    _add_model_args(p)


def _command(group, name, summary):
    return group.add_parser(name, help=summary, description=summary)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="imgsearch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    from .metadata import register_metadata
    metadata = register_metadata(sub)
    from .vision import register_vision
    vision = register_vision(sub)
    s = _command(sub, "serve", "run the local API for the app")
    s.add_argument("--port", type=int, default=0, help="local API port (0 chooses a free port)")
    s.add_argument("--token", default=None, help="shared secret (default: random, printed on startup)")
    _add_model_args(s)
    s.set_defaults(fn=cmd_serve)

    from .workflow import register
    register(sub)
    i = _command(sub, "clip-index", "build or resume a MobileCLIP folder index")
    i.add_argument("path", type=Path, help="photo library directory")
    i.add_argument("--reset", action="store_true", help="discard the existing index first")
    _add_model_args(i)
    i.set_defaults(fn=cmd_index)

    q = _command(sub, "search", "search a MobileCLIP folder index")
    q.add_argument("path", type=Path, help="photo library directory")
    q.add_argument("query", help="text describing the photos to find")
    q.add_argument("-k", type=int, default=10, help="maximum results (default 10)")
    q.add_argument("--date-from", help="earliest capture date (YYYY-MM-DD)")
    q.add_argument("--date-to", help="latest capture date (YYYY-MM-DD)")
    q.add_argument("--camera", help="filter by camera")
    q.add_argument("--folder", help="filter by folder")
    q.add_argument("--per-folder-cap", type=int, default=None, help="maximum hits from one folder")
    _add_model_args(q)
    q.set_defaults(fn=cmd_search)

    t = _command(sub, "selftest", "load the model and run the GPU self-test")
    _add_model_args(t)
    t.set_defaults(fn=cmd_selftest)

    g = _command(sub, "tags", "manage Finder tags using the embedding index")
    gs = g.add_subparsers(dest="tags_cmd", required=True)

    x = _command(gs, "selftest", "check that tags can be written on this drive (touches no photo)")
    x.add_argument("path", type=Path, help="photo library directory")
    x.set_defaults(fn=cmd_tags_selftest)

    x = _command(gs, "preview", "dry run: what would be tagged (writes nothing)")
    _add_tagging_args(x)
    x.add_argument("--html", type=Path, default=None, help="also write a contact sheet of borderline cases")
    x.set_defaults(fn=cmd_tags_preview)

    x = _command(gs, "apply", "write the tags onto the files (recorded, so it can be undone)")
    _add_tagging_args(x)
    x.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    x.set_defaults(fn=cmd_tags_apply)

    x = _command(gs, "status", "tags imgsearch has written, and the runs they came from")
    x.add_argument("path", type=Path, help="photo library directory")
    x.set_defaults(fn=cmd_tags_status)

    x = _command(gs, "undo", "remove tags imgsearch added (never your own)")
    x.add_argument("path", type=Path, help="photo library directory")
    sel = x.add_mutually_exclusive_group(required=True)
    sel.add_argument("--run", type=int, help="undo one apply run (see `tags status`)")
    sel.add_argument("--tag", help="undo one tag everywhere")
    sel.add_argument("--all", action="store_true", help="undo everything imgsearch tagged")
    x.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    x.set_defaults(fn=cmd_tags_undo)

    nested = [f"  {group} {name}" for group, commands in
              (("vision", vision), ("metadata", metadata), ("tags", gs))
              for name in commands.choices]
    ap.epilog = "Subcommands\n" + "\n".join(nested) + (
        "\n\nAppend -h or --help to any command for options.\n"
        "Example  python -m imgsearch vision search -h")
    args = ap.parse_args(argv)
    if hasattr(args, "url"):
        from . import config
        try:
            url, model = config.vision_defaults()
        except (OSError, ValueError) as exc:
            ap.error(f"Cannot read model configuration: {exc}")
        if args.url is None:
            args.url = url
        if getattr(args, "model", None) is None:
            args.model = model
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
