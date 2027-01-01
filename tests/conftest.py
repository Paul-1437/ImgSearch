import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also inherited by spawned workers

from imgsearch import config  # noqa: E402


@pytest.fixture(autouse=True)
def small_pool(monkeypatch, tmp_path):
    from imgsearch import vision_batch, workflow
    monkeypatch.setattr(config, "DATA", tmp_path / ".program-data")
    for module in (vision_batch, workflow):
        monkeypatch.setattr(module, "DATABASE", config.DATA / "vision.sqlite3")
    monkeypatch.setattr(config, "DECODE_WORKERS", 2)
    monkeypatch.setattr(config, "BATCH_SIZE", 4)
    monkeypatch.setattr(config, "COMMIT_EVERY", 4)


def make_jpeg(path: Path, color, size=(640, 480), taken=None, make=None, model=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    exif = Image.Exif()
    if make:
        exif[271] = make
    if model:
        exif[272] = model
    if taken:
        exif.get_ifd(0x8769)[36867] = taken        # DateTimeOriginal "YYYY:MM:DD HH:MM:SS"
    if make or model or taken:
        img.save(path, "JPEG", exif=exif)
    else:
        img.save(path, "JPEG")


@pytest.fixture
def library(tmp_path) -> Path:
    """A small tree: 3 red, 2 green, 2 blue images, plus junk that must be ignored."""
    root = tmp_path / "drive"
    make_jpeg(root / "trip/a_red1.jpg", (230, 10, 10), taken="2024:06:01 10:00:00", make="Canon", model="Canon EOS R5")
    make_jpeg(root / "trip/a_red2.jpg", (220, 20, 20), taken="2024:06:02 11:00:00", make="Canon", model="Canon EOS R5")
    make_jpeg(root / "trip/a_green1.jpg", (10, 230, 10), taken="2024:07:15 09:00:00", make="SONY", model="ILCE-7M4")
    make_jpeg(root / "city/b_green2.jpg", (20, 220, 20))
    make_jpeg(root / "city/b_blue1.jpg", (10, 10, 230), taken="2023:01:05 08:30:00")
    make_jpeg(root / "city/deep/c_blue2.jpg", (20, 20, 220))
    Image.new("RGBA", (200, 200), (255, 0, 0, 255)).save(root / "city/d_red3.png")
    # junk that must never be indexed
    (root / ".DS_Store").write_bytes(b"x")
    (root / "trip/._a_red1.jpg").write_bytes(b"x")
    (root / "trip/clip.mov").write_bytes(b"x")
    (root / "trip/notes.txt").write_text("hi")
    (root / ".Trashes").mkdir()
    make_jpeg(root / ".Trashes/ghost.jpg", (1, 2, 3))
    return root


@pytest.fixture
def cache_dir(tmp_path) -> Path:
    return tmp_path / "cache"
