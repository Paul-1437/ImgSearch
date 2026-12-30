"""Image decoding. Runs in worker *processes*; must not import torch.

One decode pass produces everything the indexer needs:
  * a model-ready uint8 crop (RGB, size x size) — normalisation happens on the GPU side
  * a JPEG thumbnail (bytes) for the UI
  * dimensions, EXIF capture time and camera
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from . import config

Image.MAX_IMAGE_PIXELS = 1_000_000_000   # personal files; avoid spurious bomb errors on huge panoramas

_EXIF_IFD = 0x8769
_TAG_MAKE, _TAG_MODEL = 271, 272
_TAG_DATETIME_ORIGINAL, _TAG_DATETIME = 36867, 306

_initialised = False


def init_worker() -> None:
    """Register optional decoders. Safe to call repeatedly."""
    global _initialised
    if _initialised:
        return
    _initialised = True
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except Exception:
        pass


@dataclass
class Decoded:
    rel_path: str
    size: int
    mtime_ns: int
    pixels: np.ndarray | None = None      # (S, S, 3) uint8
    thumb: bytes | None = None
    width: int | None = None
    height: int | None = None
    taken_at: str | None = None
    camera: str | None = None
    error: str | None = None


def _open_raw(path: str) -> Image.Image:
    """RAW files: use the embedded JPEG preview instead of demosaicing (much faster)."""
    try:
        import rawpy  # type: ignore
    except ImportError:
        # DNG is TIFF-based and sometimes opens directly in Pillow; try that before giving up.
        try:
            return Image.open(path)
        except Exception as e:
            raise RuntimeError(
                "RAW support needs the 'rawpy' package (pip install rawpy)"
            ) from e
    with rawpy.imread(path) as raw:
        try:
            thumb = raw.extract_thumb()
        except Exception as e:
            raise RuntimeError(f"no embedded preview in RAW file: {e}") from e
    if thumb.format == rawpy.ThumbFormat.JPEG:
        return Image.open(io.BytesIO(thumb.data))
    if thumb.format == rawpy.ThumbFormat.BITMAP:
        return Image.fromarray(thumb.data)
    raise RuntimeError("unsupported RAW preview format")


def _to_rgb(img: Image.Image) -> Image.Image:
    mode = img.mode
    if mode == "RGB":
        return img
    if mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        peak = 65535.0 if arr.max() > 255 else 255.0
        arr8 = np.clip(arr / peak * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr8).convert("RGB")
    if mode in ("RGBA", "LA") or (mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def _exif_fields(img: Image.Image) -> tuple[str | None, str | None, int]:
    """(taken_at ISO string, camera, orientation). Never raises."""
    taken, camera, orientation = None, None, 1
    try:
        exif = img.getexif()
        orientation = int(exif.get(274, 1) or 1)
        make = (exif.get(_TAG_MAKE) or "").strip().strip("\x00")
        model = (exif.get(_TAG_MODEL) or "").strip().strip("\x00")
        if model:
            camera = model if model.lower().startswith(make.lower()) else f"{make} {model}".strip()
        elif make:
            camera = make
        raw_dt = None
        try:
            raw_dt = exif.get_ifd(_EXIF_IFD).get(_TAG_DATETIME_ORIGINAL)
        except Exception:
            pass
        raw_dt = raw_dt or exif.get(_TAG_DATETIME)
        if isinstance(raw_dt, bytes):
            raw_dt = raw_dt.decode("ascii", "ignore")
        if isinstance(raw_dt, str) and len(raw_dt) >= 19:
            # "YYYY:MM:DD HH:MM:SS" -> ISO 8601
            d, t = raw_dt[:10].replace(":", "-"), raw_dt[11:19]
            if d[:4].isdigit() and d[:4] != "0000":
                taken = f"{d}T{t}"
    except Exception:
        pass
    return taken, camera, orientation


def _center_crop(img: Image.Image, size: int) -> Image.Image:
    """Shortest side -> size (bicubic), then centre crop — matches CLIP preprocessing."""
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return img.crop((left, top, left + size, top + size))


def decode_one(abs_path: str, rel_path: str, size: int, mtime_ns: int, model_input: int) -> Decoded:
    """Decode a single file. Returns a Decoded with `error` set on failure; never raises."""
    init_worker()
    out = Decoded(rel_path=rel_path, size=size, mtime_ns=mtime_ns)
    try:
        ext = os.path.splitext(abs_path)[1].lower()
        img = _open_raw(abs_path) if ext in config.RAW_EXTS else Image.open(abs_path)
        with img:
            taken, camera, orientation = _exif_fields(img)
            out.taken_at, out.camera = taken, camera
            ow, oh = img.size
            if orientation in (5, 6, 7, 8):
                ow, oh = oh, ow
            out.width, out.height = ow, oh

            # JPEG: let libjpeg decode at reduced scale (big speed-up on large files).
            # Keep both dimensions >= thumbnail size so the model crop loses nothing.
            if img.format == "JPEG":
                img.draft("RGB", (config.THUMB_SIZE, config.THUMB_SIZE))
            img.load()
            rgb = _to_rgb(img)
            rgb = ImageOps.exif_transpose(rgb) if orientation != 1 else rgb

        # Thumbnail (longest side = THUMB_SIZE), never upscaled.
        thumb = rgb.copy()
        thumb.thumbnail((config.THUMB_SIZE, config.THUMB_SIZE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, "JPEG", quality=config.THUMB_QUALITY, optimize=True)
        out.thumb = buf.getvalue()

        out.pixels = np.asarray(_center_crop(rgb, model_input), dtype=np.uint8)
    except Exception as e:  # corrupt / unsupported file: report, don't crash the run
        out.error = f"{type(e).__name__}: {e}"
        out.pixels = None
        out.thumb = None
    return out
