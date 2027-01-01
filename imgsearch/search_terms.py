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


# Match whole visual terms only. A narrower phrase can imply a standard
# pair, but the reverse is not true (cloudy does not imply overcast).
VISUAL_PAIRS = {
    ("night view", "夜景"): ("night cityscape", "城市夜景", "night skyline", "night scene"),
    ("night cityscape", "城市夜景"): (),
    ("cloudy sky", "多云天空"): ("多云的天空", "cloudy skies", "overcast sky", "overcast",
                              "overcast skies", "阴天", "阴天的", "阴沉的天空"),
    ("overcast sky", "阴天"): ("overcast", "overcast skies", "阴天的", "阴沉的天空"),
    ("mountains", "山脉"): ("mountain range", "mountain ranges"),
    ("aerial view", "鸟瞰"): ("鸟瞰图", "bird's-eye view", "bird’s-eye view"),
    ("seagull", "海鸥"): ("seagulls",),
    ("city skyline", "城市天际线"): (),
    ("lakeside town", "湖畔小镇"): ("湖畔城镇",),
    ("green fields", "绿色田野"): (),
    ("suspension bridge", "悬索桥"): ("吊桥",),
    ("helicopter", "直升机"): ("helicopters",),
    ("skyscraper", "摩天大楼"): ("skyscrapers",),
    ("dusk", "黄昏"): ("黄昏天空", "dusk sky"),
    ("silhouette", "剪影"): ("silhouettes",),
}


def normalized_visual(words):
    result = unique(words)
    seen = {norm(term) for term in result}
    for pair, variants in VISUAL_PAIRS.items():
        if seen.intersection(pair + variants):
            result.extend(unique(pair, seen))
    # Only add cityscape for a night view with explicit city evidence.
    if "night view" in seen and seen.intersection({"city skyline", "city lights", "城市灯光"}):
        result.extend(unique(("night cityscape", "城市夜景"), seen))
    return result


# Promote only complete positive descriptions. Neither free text, uncertain
# notes nor a folder name can supply evidence for a new visual keyword.
ACCESSORY = re.compile(
    r"(?:(?:wearing|wears) )?(?:an? )?"
    r"(?:(?:black|white|brown|blue|green|red|yellow|beige|dark) )?"
    r"(sunglasses|sun glasses|太阳镜|墨镜|(?:sun |bucket |straw |baseball )?hat|帽子|渔夫帽|遮阳帽)"
)
PERSON = {"man", "woman", "person", "boy", "girl", "child", "男子", "女子", "男人", "女人", "男孩", "女孩"}


def visual_terms(obs):
    words = normalized_visual(obs.get("keywords", []))
    details = []
    for subject in obs["subjects"]:
        details.append(subject["label"])
        if norm(subject["label"]) in PERSON:
            details.extend(subject.get("attributes", []))
    additions = []
    for text in words + details:
        term = norm(text)
        if term in {"streetlight", "street light", "street lamp", "streetlamp", "街灯", "路灯"}:
            additions.extend(["street light", "streetlight", "路灯"])
        match = ACCESSORY.fullmatch(term)
        if match:
            if match[1] in {"sunglasses", "sun glasses", "太阳镜", "墨镜"}:
                additions.extend(["sunglasses", "太阳镜", "墨镜"])
            else:
                additions.extend(["hat", "帽子"])
    return unique(words + additions)


def vocabulary(obs, root, relative, parents=()):
    explicit = visual_terms(obs)
    folders = folder_terms(root, relative, parents)
    visible = norm(" ".join([obs["caption"], obs["caption_zh"], *explicit,
                             *(s["label"] for s in obs["subjects"])]))
    related = list(obs.get("related", []))
    # Subject lists can omit bystanders. Keep the count a search suggestion.
    if sum(norm(s["label"]) in PERSON for s in obs["subjects"]) == 2:
        related.extend(["two people", "两个人"])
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
    # Broader categories inferred from captions remain related only.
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
    if phrase == "鸟":
        return bool(re.search("鸟(?!瞰)", value))
    if phrase == "bird":
        return "bird" in re.sub(r"\bbird['’]?s?[- ]eye\b", "", value)
    # A bare branch can belong to a flowering tree. The adjective
    # describes the branch in these noun compounds.
    if phrase in {"bare tree", "leafless tree"}:
        return bool(re.search(re.escape(phrase) + r"s?\b(?![- ]branch(?:es)?\b)", value))
    if phrase in {"光秃的树", "光秃秃的树", "枯树"}:
        return bool(re.search(re.escape(phrase) + "(?!枝)", value))
    if phrase == "hat":
        return matches(value, "hat") or matches(value, "hats")
    if phrase in {"海", "河", "江", "湖"}:
        return phrase == value or bool(water_kinds(value) & water_kinds(phrase))
    return phrase in value


def find(groups, obs, query, *, captions=True):
    fields = {**groups, "caption": [obs["caption"], obs["caption_zh"]]} if captions else groups
    return [key for key, values in fields.items()
            if any(contains(v, query) for v in values)]
