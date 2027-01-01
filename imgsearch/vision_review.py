"""Offline review for local vision runs, without a model or publication."""
import base64
from contextlib import closing
from html import escape
import io
import json
from pathlib import Path
import re
import sqlite3
import sys

from . import vision
from .metadata import digest
from .search_terms import find, vocabulary

HEADER = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>ImgSearch · Recognition review</title>
<style>
body{font:16px/1.5 system-ui;background:#f5f6f4;color:#192926;max-width:1160px;margin:auto;padding:4vw}
h1{letter-spacing:-1px;margin:0}small,header{color:#496460}
section{background:white;display:grid;grid-template-columns:40% 1fr;gap:24px;
margin:20px 0;padding:20px;border-radius:12px;overflow-wrap:anywhere}
img{max-width:100%;max-height:480px;object-fit:contain}
figure{margin:0;display:grid;place-items:center;background:#edf0ec}
h2{font-size:17px;margin:0}span{display:inline-block;background:#e2f2ea;padding:3px 9px;
margin:2px;border-radius:6px;font-size:14px}strong{color:#914624}
@media(max-width:700px){section{grid-template-columns:1fr}}
</style><body>"""


def read_run(db, number):
    db.row_factory = sqlite3.Row
    row = db.execute("SELECT * FROM vision_runs WHERE id=?", (number,)).fetchone()
    if not row:
        raise ValueError("Unknown run")
    return row


def items(db, run):
    return db.execute("""SELECT i.*, r.observation, r.sha, r.seconds, r.attempts FROM vision_items i
        LEFT JOIN vision_results r ON i.cache_key=r.cache_key WHERE i.run=? ORDER BY i.number""",
                      (run,))


def thumbnail(root, item):
    from PIL import Image
    path = root / item["relative"]
    if not path.is_relative_to(root) or path.resolve() != path or digest(path) != item["sha"]:
        return "Source changed or missing"
    with Image.open(io.BytesIO(vision.preview(path))) as image:
        image.thumbnail((640, 480))
        data = base64.b64encode(vision.jpeg(image)).decode("ascii")
    return f'<img loading="lazy" alt="Photo preview" src="data:image/jpeg;base64,{data}">'


def warnings(item, obs):
    if item["state"] == "failed" or item["error"]:
        return ["Recognition failed"]
    if not obs:
        return ["Missing result"]
    reasons = []
    if (item["attempts"] or 0) > 1:
        reasons.append("Required a validation retry")
    en, zh = obs["caption"], obs["caption_zh"]
    if not re.search("[A-Za-z]", en) or not re.search("[一-鿿]", zh):
        reasons.append("Check caption languages")
    # Some observations combine both languages in one term or group them by
    # language. Check coverage without assuming alternating list positions.
    for key, label in (("keywords", "keywords"), ("related", "related searches")):
        terms = obs.get(key, [])
        if not terms and key == "related":
            continue
        latin = sum(bool(re.search("[A-Za-z]", term)) for term in terms)
        han = sum(bool(re.search("[一-鿿]", term)) for term in terms)
        if not latin or latin != han:
            reasons.append(f"Check bilingual {label}")
    if re.search(r"\b(maybe|possibly|probably|likely|perhaps|might|appears to)\b|可能|似乎|疑似|也许",
                 en + " " + zh, re.I):
        reasons.append("Speculative caption")
    return reasons


# Demote only standalone unknown details. Keep guesses and alternatives.
BACKGROUND_DETAIL = re.compile(
    r"(?:(?:exact|specific) )?(?:(?:city )?location(?: name)?|time of (?:day|night|year)|"
    r"(?:plant|bird|tree|flower) species|building name)|"
    r"(?:具体|确切)?(?:拍摄地点|地点|地名|拍摄时间|树种|鸟类品种|植物品种)", re.I
)


def needs_review(notes):
    return any(t.strip() and not BACKGROUND_DETAIL.fullmatch(t.strip()) for t in notes)


def review_rows(db, args):
    groups = {"Failed": [], "Check accuracy": [], "Uncertain": [], "Other results": []}
    for item in items(db, args.run):
        failed = item["state"] == "failed" or item["error"]
        if args.failed_only and not failed:
            continue
        obs = json.loads(item["observation"]) if item["observation"] else {}
        reasons = warnings(item, obs)
        if failed:
            group = "Failed"
        elif reasons:
            group = "Check accuracy"
        elif needs_review(obs["uncertain"]):
            group = "Uncertain"
        elif getattr(args, "debug", False):
            group = "Other results"
        else:
            continue
        groups[group].append((item, obs, reasons))
    return groups


def export(db, args):
    run = read_run(db, args.run)
    root = Path(run["root"])
    settings = json.loads(run["settings"])
    model = settings["model"]
    if args.output.suffix.lower() != ".html":
        raise ValueError("Choose a new .html file")
    with args.output.open("x", encoding="utf-8") as out:
        out.write(HEADER)
        sections = review_rows(db, args)
        shown = sum(map(len, sections.values()))
        mode = "Failures only" if args.failed_only else (
            "Debug · all results" if getattr(args, "debug", False) else "Flagged results")
        out.write(f'<header>IMGSEARCH · RUN {args.run} · {escape(model)}</header>'
                  f'<h1>{mode}</h1><p>{escape(run["state"])} · {shown} shown · '
                  f'{run["total"]} selected at indexing</p>')
        if not shown:
            out.write("<p>No results match this view.</p>")
        for label, rows in sections.items():
            if not rows:
                continue
            out.write(f"<h2>{label} ({len(rows)})</h2>")
            for item, obs, reasons in rows:
                photo = "Preview unavailable"
                if item["observation"]:
                    try:
                        photo = thumbnail(root, item)
                    except Exception:
                        pass
                out.write(f'<section><figure>{photo}</figure><div><small>#{item["number"]} · '
                          f'{escape(item["state"])}</small><h2>{escape(item["relative"])}</h2>')
                if reasons:
                    out.write(f'<p><strong>{escape(" · ".join(reasons))}</strong></p>')
                if item["error"]:
                    out.write(f'<strong>{escape(item["error"])}</strong>')
                elif item["observation"]:
                    out.write(f'<p>{escape(obs["caption"])}<br>{escape(obs["caption_zh"])}</p>')
                    groups = vocabulary(obs, root, item["relative"], settings.get("parents", []))
                    for key, label in (("visual", "Visual keywords"), ("folder", "Folder context · unverified"),
                                       ("related", "Related searches · possible associations")):
                        if groups[key]:
                            out.write(f"<div><small>{label}</small></div>")
                            for phrase in groups[key]:
                                out.write(f'<span>{escape(phrase)}</span>')
                    if obs["uncertain"]:
                        out.write(f'<p><strong>Uncertain · </strong>{escape(", ".join(obs["uncertain"]))}</p>')
                    detail = escape(json.dumps(obs, ensure_ascii=False, indent=2))
                    out.write(f'<details><summary>Details · {item["seconds"]:.1f}s</summary>'
                              f'<pre style="white-space:pre-wrap">{detail}</pre></details>')
                out.write('</div></section>')
        out.write('</body></html>')


SEARCH_FIELDS = {"all": ("visual", "folder", "related"), "no-folders": ("visual", "related"),
                 "visual-only": ("visual",), "keywords": ("visual",)}


def match_sources(groups, obs, terms, mode):
    fields = {key: groups[key] for key in SEARCH_FIELDS[mode]}
    hits = [find(fields, obs, q, captions=mode != "keywords") for q in terms]
    return list(dict.fromkeys(source for hit in hits for source in hit)) if all(hits) else []


def search(db, number, query, also=(), *, no_folders=False, visual_only=False):
    if not all(q.strip() for q in (query, *also)):
        raise ValueError("Enter a search phrase")
    run = read_run(db, number)
    root = Path(run["root"])
    parents = json.loads(run["settings"]).get("parents", [])
    mode = "visual-only" if visual_only else "no-folders" if no_folders else "all"
    for item in items(db, number):
        if not item["observation"]:
            continue
        obs = json.loads(item["observation"])
        groups = vocabulary(obs, root, item["relative"], parents)
        sources = match_sources(groups, obs, (query, *also), mode)
        if sources:
            yield dict(number=item["number"], path=str(root / item["relative"]),
                       matched=sources, terms={k: groups[k] for k in SEARCH_FIELDS[mode]})


def review(args):
    try:
        with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if args.operation == "evaluate":
                from .evaluation import evaluate
                db.execute("BEGIN")
                cases = json.loads(args.cases.read_text(encoding="utf-8"))
                print(json.dumps(evaluate(db, args.run, cases, args.mode), ensure_ascii=False, indent=2))
            elif args.operation == "search":
                for hit in search(db, args.run, args.query, args.also,
                                  no_folders=args.no_folders, visual_only=args.visual_only):
                    print(json.dumps(hit, ensure_ascii=False))
            elif args.operation == "runs":
                db.row_factory = sqlite3.Row
                for row in db.execute("""SELECT r.id,root,started,r.state,total,count(i.number) processed,
                        sum(i.state='failed') failed FROM vision_runs r LEFT JOIN vision_items i
                        ON r.id=i.run GROUP BY r.id ORDER BY r.id DESC LIMIT 20"""):
                    print(json.dumps(dict(row), ensure_ascii=False))
            else:
                export(db, args)
                print(args.output.resolve())
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Review error: {exc}", file=sys.stderr)
        return 1


def register_review(commands, database):
    descriptions = {
        "runs": "List the 20 most recent recognition runs.",
        "evaluate": "Measure bilingual retrieval against a private JSON judgment file offline.",
        "review": "Export flagged results to private HTML. Use --debug for all results.",
        "search": "Search saved captions, keywords, folder labels and related terms offline.",
    }
    for name, description in descriptions.items():
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--database", type=Path, default=database, help="SQLite file containing vision results")
        if name != "runs":
            cmd.add_argument("--run", type=int, required=True, help="recognition run ID from vision runs")
        if name == "evaluate":
            cmd.add_argument("--cases", type=Path, required=True, help="JSON with bilingual queries and expected review numbers")
            cmd.add_argument("--mode", choices=tuple(SEARCH_FIELDS), default="all", help="search scope (default all)")
        if name == "search":
            cmd.add_argument("query", help="English or Chinese search phrase")
            cmd.add_argument("--also", action="append", default=[], help="require another phrase")
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--no-folders", action="store_true", help="exclude folder context from all phrases")
            mode.add_argument("--visual-only", action="store_true", help="only captions and visual keywords")
        if name == "review":
            cmd.add_argument("--output", type=Path, required=True, help="new private .html file with embedded previews")
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--failed-only", action="store_true", help="show only failures")
            mode.add_argument("--debug", action="store_true", help="include all results and full details")
        cmd.set_defaults(fn=review)
