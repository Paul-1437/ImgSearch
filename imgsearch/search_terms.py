"""Build local search vocabulary separately from cached visual observations."""
from pathlib import Path
import re
import unicodedata

# Expand exact folder names only. Retain unfamiliar labels verbatim.
ALIASES = {
    "沈阳": ["Shenyang"], "shenyang": ["沈阳"],
    "chicago": ["芝加哥"], "downtown chicago": ["Chicago", "芝加哥", "芝加哥市中心"],
    "evanston": ["埃文斯顿"], "云南": ["Yunnan"], "yunnan": ["云南"],
    "dji": ["大疆"], "大疆": ["DJI"], "drone": ["无人机"], "无人机": ["drone"],
    "航拍": ["aerial photography"], "east coast": ["东海岸"],
    "july 4": ["July 4th", "7月4日"], "旅拍": ["travel photography"],
    "on flight": ["飞行途中"], "edited": ["已编辑"],
}
IGNORE = {"dcim", "photos", "pictures", "image", "images", "processed:selected photos",
          "processed: selected photos", "clip", "originals", "exports"}

WATER = {
    "river": ("river", "rivers", "江", "河", "河流", "江河", "河面"),
    "sea": ("sea", "seas", "ocean", "海", "大海", "海洋", "海面"),
    "lake": ("lake", "lakes", "湖", "湖泊", "湖面"),
    "pond": ("pond", "池塘", "水塘"),
    "pool": ("swimming pool", "泳池", "游泳池"),
}
BROAD = {
    "bridge": ["bridge", "桥", "桥梁"],
    "seagull": ["seagull", "gull", "海鸥", "bird", "鸟"],
    "helicopter": ["helicopter", "直升机", "aircraft", "飞行器"],
    "ship": ["ship", "船", "船只", "船舶"],
}


def norm(text):
    return unicodedata.normalize("NFKC", text.strip()).casefold()


def unique(words, seen=None):
    seen = set() if seen is None else seen
    result = []
    for word in words:
        key = norm(word)
        if key and key not in seen:
            result.append(word.strip())
            seen.add(key)
    return result


def folder_terms(root, relative, parents=()):
    labels = []
    for original in [*parents, Path(root).name, *Path(relative).parent.parts]:
        name = unicodedata.normalize("NFC", original).strip()
        if not name or norm(name) in IGNORE or name.startswith("."):
            continue
        # Finder displays a literal slash within a name as ':' to POSIX.
        name = re.sub(r"(?<=\d):(?=\d{2}$)", "/", name)
        labels.append(name)
        trip = re.sub(r"^\d{2,4}\s*[-–_]\s*(?=\D)", "", name)
        if trip != name:
            labels.append(trip)
        for part in re.split(r"\s*[&＆+]\s*", trip):
            place = re.sub(r"\s*20\d\d(?:/\d{2,4}|年\s*\d+月)?$", "", part).strip()
            if place and place != part:
                labels.extend([place, part[len(place):].strip()])
            labels.append(part)
            labels.extend(ALIASES.get(norm(place or part), []))
            if re.fullmatch(r"day [0-9]+ on flight", norm(part)):
                labels.extend([" ".join(part.split()[:2]),
                               "On flight", "飞行途中"])
    return unique(labels)


def matches(text, phrase):
    if phrase.isascii():
        return bool(re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text))
    return phrase in text


def water_kinds(text):
    # Avoid matches such as 上海, 河南, 海鸥, 湖南 and "Seattle".
    return {kind for kind, words in WATER.items()
            if any(matches(text, w) for w in words if len(w) > 1)
            or text in words}


# Avoid unrelated substrings such as 花园 (garden), 花纹 (pattern) and 烟花 (fireworks).
FLOWER_ZH = re.compile(r"^花$|花[朵卉瓣蕊开丛束]|[桃杏樱梅梨荷莲菊桂春开鲜繁野红黄粉白紫蓝色]花")
FLOWER_EN = re.compile(r"\b(?:flowers?|flowering|wildflowers?|blossoms?|petals?)\b")
BUILDING = re.compile(r"\bbuildings?\b|建筑|楼房|高楼|大楼")


def vocabulary(obs, root, relative, parents=()):
    explicit = unique(obs.get("keywords", []))
    folders = folder_terms(root, relative, parents)
    visible = norm(" ".join([obs["caption"], obs["caption_zh"], *explicit,
                             *(s["label"] for s in obs["subjects"])]))
    related = list(obs.get("related", []))
    for group, synonyms in BROAD.items():
        if matches(visible, group) or matches(visible, group + "s") or any(
                matches(visible, w) for w in synonyms if not w.isascii() and len(w) > 1):
            related.extend(synonyms)

    # Only the image can narrow an ambiguous association.
    known = water_kinds(visible)
    open_water = any(matches(visible, t) for t in (
        "body of water", "open water", "waterfront", "shoreline", "harbor",
        "水域", "水面", "港口", "岸边")) or (
            matches(visible, "water") and any(matches(visible, t) for t in
            ("ship", "ships", "boat", "boats", "ferry", "bridge", "coast")))
    if open_water or known:
        related.extend(["water", "水面", "waterscape", "水景"])
        if known:
            for kind in sorted(known):
                related.extend(WATER[kind])
        else:
            related.extend(["river", "河流", "河", "sea", "ocean", "海", "大海", "海洋"])
    if known:
        related = [word for word in related if not (water_kinds(norm(word)) - known)]
    # Bilingual aliases remain associations, never added to visual keywords.
    evidence = [visible, *(norm(t) for t in explicit + related)]
    if any(FLOWER_EN.search(t) or FLOWER_ZH.search(t) for t in evidence):
        related.extend(["flower", "flowers", "花", "花朵"])
    if any(BUILDING.search(t) for t in evidence):
        related.extend(["building", "buildings", "建筑", "建筑物"])
    # Deduplicate within the image sources only. A misplaced folder must not
    # suppress an identically named visual or related match.
    return {"visual": explicit, "folder": folders,
            "related": unique(related, {norm(t) for t in explicit})}


def contains(value, query):
    value = norm(value)
    phrase = norm(query)
    # Substrings like "sea" in "seagull" and 海 in 上海 are unrelated.
    if phrase in {"sea", "river", "ocean", "lake", "pond"}:
        return matches(value, phrase) or matches(value, phrase + "s")
    if phrase == "花":
        return bool(FLOWER_ZH.search(value))
    if phrase in {"海", "河", "江", "湖"}:
        return phrase == value or bool(water_kinds(value) & water_kinds(phrase))
    return phrase in value


def find(groups, obs, query):
    fields = {**groups, "caption": [obs["caption"], obs["caption_zh"]]}
    return [key for key, values in fields.items()
            if any(contains(v, query) for v in values)]
