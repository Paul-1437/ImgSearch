from pathlib import Path
from imgsearch.search_terms import folder_terms, vocabulary, find


def test_water_ambiguity():
    obs = dict(caption="Ships below a suspension bridge over a body of water",
               caption_zh="悬索桥下有船", subjects=[], keywords=["bridge", "船"])
    terms = vocabulary(obs, Path("Photos"), "23.heic")
    for word in ("river", "sea", "河流", "大海"):
        assert find(terms, obs, word) == ["related"]
    assert obs["keywords"] == ["bridge", "船"]
    obs["related"] = ["sea", "ocean", "大海", "river crossing"]
    river = vocabulary(obs, Path("Chicago River"), "23.heic")
    assert "river crossing" in river["related"]
    assert river["related"] == vocabulary(obs, Path("Photos"), "23.heic")["related"]
    assert "ocean" in river["related"] and "大海" in river["related"]
    obs.update(caption="Boats on a lake", caption_zh="湖面上的小船")
    lake = vocabulary(obs, Path("Photos"), "23.heic")
    assert not find(lake, obs, "sea")
    assert not find(lake, obs, "river")


def test_folder_names_and_scope():
    labels = folder_terms(Path("云南 2018:19"), "Day 1 On flight/DJI/IMG.heic")
    assert {"云南", "2018/19", "Yunnan", "大疆", "DJI", "Day 1 On flight"} <= set(labels)
    assert "drone" not in labels
    labels = folder_terms(Path("云南 2019年 3月"), "100MSDCF/IMG.heic")
    assert "2019年 3月" in labels and "100MSDCF" in labels
    assert "DJI" not in labels
    assert "Evanston" not in folder_terms(Path("Downtown Chicago"), "Air/IMG.heic")


def test_no_water_aliases_from_unrelated_words():
    obs = dict(caption="A glass of water", caption_zh="一杯水", subjects=[], keywords=[])
    assert not vocabulary(obs, Path("上海"), "pic.jpg")["related"]


def test_sea_is_not_a_seagull():
    obs = dict(caption="A seagull", caption_zh="一只海鸥", subjects=[], keywords=["seagull"])
    groups = vocabulary(obs, Path("上海"), "gull.jpg")
    assert not find(groups, obs, "sea")
    assert not find(groups, obs, "海")


def test_bilingual_camera_folder_context():
    terms = folder_terms(Path("image"), "sample.ARW", ["沈阳", "Camera A"])
    assert terms == ["沈阳", "Shenyang", "Camera A"]
    assert "沈阳" in folder_terms(Path("Shenyang"), "sample.HIF")


def test_misfiled_lake_keeps_image_terms_even_with_overlapping_labels():
    obs = dict(caption="Boats on a lake", caption_zh="湖面上的小船", subjects=[],
               keywords=["boats"], related=["shore", "ocean"])
    clean = vocabulary(obs, Path("Photos"), "x.jpg")
    wrong = vocabulary(obs, Path("Ocean"), "shore/x.jpg", ["river", "boats"])
    assert wrong["visual"] == clean["visual"]
    assert wrong["related"] == clean["related"]
    assert find(wrong, obs, "ocean") == ["folder"]
    assert set(find(wrong, obs, "shore")) == {"related", "folder"}
    assert "lake" in wrong["related"]


def test_bilingual_categories_are_related_only():
    obs = dict(caption="A scene", caption_zh="风景", subjects=[], keywords=["桃花", "building"])
    terms = vocabulary(obs, Path("Photos"), "x.jpg")
    assert terms["visual"] == obs["keywords"]
    for term in ("flower", "建筑"):
        assert find(terms, obs, term) == ["related"]
    obs["keywords"] = ["烟花", "花园", "花纹"]
    terms = vocabulary(obs, Path("Flowers"), "x.jpg")
    assert find(terms, obs, "flower") == ["folder"]
    assert not find(terms, obs, "花")


def test_visual_pairs_are_additive_and_directional():
    from imgsearch.search_terms import normalized_visual
    words = ["Night Cityscape", "多云的天空", "seagulls", "overcast coat"]
    result = normalized_visual(words)
    assert result[:len(words)] == words
    assert {"night view", "夜景", "城市夜景", "cloudy sky", "多云天空", "seagull", "海鸥"} <= set(result)
    assert "阴天" not in result
    assert normalized_visual(result) == result
    assert "cloudy sky" in normalized_visual(["阴天"])
    assert "night cityscape" not in normalized_visual(["夜景"])
    obs = dict(caption="night cityscape", caption_zh="夜景", subjects=[], related=["overcast sky"])
    assert vocabulary(obs, Path("Night view"), "image.jpg")["visual"] == []
    assert "night cityscape" in normalized_visual(["夜景", "城市天际线"])
    assert "dusk" in normalized_visual(["黄昏天空"])
