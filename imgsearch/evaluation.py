"""Evaluate saved bilingual queries against judged file identities, offline."""
import hashlib
import json
from pathlib import Path

from .search_terms import vocabulary
from .vision_review import SEARCH_FIELDS, items, match_sources, read_run


def numbers(values, field):
    if (not isinstance(values, list) or any(type(n) is not int or n < 1 for n in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{field} must be a list of distinct positive review numbers")
    return set(values)


def score(hits, expected):
    found = set(hits)
    return dict(hits=hits, tp=len(found & expected), extra=sorted(found - expected),
                missed=sorted(expected - found),
                hit_at_10=bool(expected.intersection(hits[:10])) if expected else None)


def ratio(n, d):
    return round(n / d, 5) if d else None


def summarize(results):
    tp = sum(r["tp"] for r in results)
    fp = sum(len(r["extra"]) for r in results)
    fn = sum(len(r["missed"]) for r in results)
    positive = [r["hit_at_10"] for r in results if r["hit_at_10"] is not None]
    negative = [not r["hits"] for r in results if r["hit_at_10"] is None]
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                positive_queries=len(positive), hit_at_10=ratio(sum(positive), len(positive)),
                negative_queries=len(negative), correct_empty=sum(negative))


def evaluate(db, run, cases, mode="all"):
    if mode not in SEARCH_FIELDS or not isinstance(cases, dict):
        raise ValueError("Expected a cases object and valid search mode")
    if type(cases.get("run")) is not int or cases["run"] != run:
        raise ValueError("Case file must specify the selected run")
    queries = cases.get("cases")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Provide at least one bilingual case")
    snapshot = read_run(db, run)
    root = Path(snapshot["root"])
    parents = json.loads(snapshot["settings"]).get("parents", [])
    scope = (numbers(cases["numbers"], "numbers") if "numbers" in cases
             else set(range(1, snapshot["total"] + 1)))
    if not scope:
        raise ValueError("Empty evaluation scope")
    documents = {}
    identities = []
    for row in items(db, run):
        n = row["number"]
        if n not in scope:
            continue
        if not row["observation"] or not row["sha"]:
            raise ValueError(f"Missing observation for #{n}")
        obs = json.loads(row["observation"])
        groups = vocabulary(obs, root, row["relative"], parents)
        documents[n] = (groups, obs)
        identities.append((n, row["sha"]))
    if scope != documents.keys():
        raise ValueError("Incomplete run coverage. Check the selected numbers and cache.")
    identity = hashlib.sha256(json.dumps(identities).encode()).hexdigest()
    if "identity" in cases and cases["identity"] != identity:
        raise ValueError("Photo identities differ from the judged set")

    details = []
    for index, case in enumerate(queries, 1):
        if not isinstance(case, dict):
            raise ValueError(f"Expected an object for case {index}")
        expected = numbers(case.get("expected"), "expected")
        excluded = numbers(case.get("exclude", []), "exclude")
        if expected & excluded or not (expected | excluded) <= scope or excluded == scope:
            raise ValueError(f"Invalid judgment scope in case {index}")
        result = dict(case=index, expected=sorted(expected), excluded=sorted(excluded))
        for lang in ("en", "zh"):
            terms = case.get(lang)
            if (not isinstance(terms, list) or not terms
                    or not all(isinstance(t, str) and t.strip() for t in terms)):
                raise ValueError(f"Provide {lang} phrases for case {index}")
            hits = [n for n, (groups, obs) in documents.items()
                    if n not in excluded and match_sources(groups, obs, terms, mode)]
            result[lang] = dict(terms=terms, **score(hits, expected))
        result["same_files"] = result["en"]["hits"] == result["zh"]["hits"]
        details.append(result)
    summary = {lang: summarize([r[lang] for r in details]) for lang in ("en", "zh")}
    summary.update(pairs=len(details), same_files=sum(r["same_files"] for r in details))
    return dict(run=run, mode=mode, photos=len(scope), identity=identity, order="scan",
                summary=summary, results=details)
