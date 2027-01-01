"""Embedding backends.

`MobileCLIPEmbedder` runs MobileCLIP2 on the Apple GPU through PyTorch MPS and refuses to
fall back to the CPU silently. `FakeEmbedder` is a tiny deterministic stand-in for tests
and for trying the UI without downloading the model.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import threading
import time
from collections import OrderedDict
from typing import Protocol

import numpy as np

from . import config


class GpuUnavailable(RuntimeError):
    """Raised instead of silently running on the CPU."""


class MissingDependency(RuntimeError):
    """A required Python package is not installed."""


class Embedder(Protocol):
    name: str
    pretrained: str
    dim: int
    input_size: int

    def encode_images(self, pixels: np.ndarray) -> np.ndarray: ...
    def encode_text(self, texts: list[str]) -> np.ndarray: ...
    def diagnostics(self) -> dict: ...


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _chip_name() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
            ).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------------------
class MobileCLIPEmbedder:
    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        pretrained: str = config.PRETRAINED,
        device: str = "mps",
        dtype: str = "float16",
    ):
        # Must be set before torch is imported: unsupported ops raise instead of running on CPU.
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
        try:
            import open_clip  # noqa: F401
            import timm  # noqa: F401
            import torch  # noqa: WPS433 (deliberate lazy import)
        except ImportError as e:
            raise MissingDependency(
                f"Missing Python package '{e.name}'. Activate the venv and run: pip install -r requirements.txt"
            ) from e

        self.torch = torch
        self.name, self.pretrained = model_name, pretrained
        self.device_name = device
        self._lock = threading.Lock()
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._warnings: list[str] = []

        if device == "mps":
            if not torch.backends.mps.is_built():
                raise GpuUnavailable("This PyTorch build has no MPS support (needs the macOS arm64 wheel).")
            if not torch.backends.mps.is_available():
                raise GpuUnavailable(
                    "PyTorch reports the MPS GPU as unavailable (needs Apple Silicon and macOS 12.3+). "
                    "Refusing to fall back to the CPU. Pass device='cpu' explicitly to override."
                )
        elif device != "cpu":
            raise ValueError(f"unknown device {device!r}")

        self.dtype = {"float16": torch.float16, "float32": torch.float32}[dtype]
        if device == "cpu" and self.dtype == torch.float16:
            self.dtype = torch.float32           # fp16 on CPU is slow and pointless

        import open_clip
        from timm.utils import reparameterize_model

        config.DATA.mkdir(mode=0o700, exist_ok=True)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=str(config.DATA / "models"))
        model = reparameterize_model(model.eval())
        self.tokenizer = open_clip.get_tokenizer(model_name, cache_dir=str(config.DATA / "models"))
        self.model = model.to(device=device, dtype=self.dtype).eval()

        self._read_preprocess(preprocess)
        try:
            self.dim = int(self._probe_dim())
        except Exception as e:      # e.g. an op unsupported on MPS: raise, never fall back to CPU
            raise GpuUnavailable(f"Model failed to run on '{device}': {type(e).__name__}: {e}") from e
        self.self_test_result = self._self_test()

    # -- preprocessing parameters taken from the model's own transform --------
    def _read_preprocess(self, preprocess) -> None:
        mean, std, size = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), None
        for t in getattr(preprocess, "transforms", []):
            cls = type(t).__name__
            if cls == "Normalize":
                mean, std = tuple(t.mean), tuple(t.std)
            elif cls == "CenterCrop":
                size = t.size if isinstance(t.size, int) else t.size[0]
        if size is None:
            vis = getattr(self.model, "visual", None)
            img_size = getattr(vis, "image_size", config.MODEL_INPUT)
            size = img_size if isinstance(img_size, int) else img_size[0]
        self.input_size = int(size)
        torch = self.torch
        dev = self.device_name
        self._mean = torch.tensor(mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    def _probe_dim(self) -> int:
        torch = self.torch
        with torch.inference_mode():
            tok = self.tokenizer(["probe"]).to(self.device_name)
            return int(self.model.encode_text(tok).shape[-1])

    # -- encoding ---------------------------------------------------------------
    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        """pixels: uint8 (B, S, S, 3) RGB. Returns float32 (B, D), L2-normalised."""
        torch = self.torch
        with self._lock, torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(pixels)).to(self.device_name)
            x = x.permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
            x = ((x - self._mean) / self._std).to(self.dtype)
            feats = self.model.encode_image(x).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            if self.device_name == "mps":
                torch.mps.synchronize()
            return feats.cpu().numpy()

    def encode_text(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        out: list[np.ndarray | None] = [self._text_cache.get(t) for t in texts]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            with self._lock, torch.inference_mode():
                tok = self.tokenizer([texts[i] for i in missing]).to(self.device_name)
                feats = self.model.encode_text(tok).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                arr = feats.cpu().numpy()
            for j, i in enumerate(missing):
                out[i] = arr[j]
                self._text_cache[texts[i]] = arr[j]
                if len(self._text_cache) > 256:
                    self._text_cache.popitem(last=False)
        return np.vstack(out)  # type: ignore[arg-type]

    # -- loud self-test -----------------------------------------------------------
    def _self_test(self) -> dict:
        torch = self.torch
        result: dict = {"ok": False, "images_per_sec": None, "warnings": self._warnings}

        # 1. Every parameter and buffer must live on the requested device.
        devices = {p.device.type for p in self.model.parameters()}
        devices |= {b.device.type for b in self.model.buffers()}
        if devices != {self.device_name}:
            raise GpuUnavailable(f"Model tensors are on {sorted(devices)}, expected only '{self.device_name}'.")

        # 2. A real forward pass must work and produce sane output (raises on unsupported ops,
        #    because PYTORCH_ENABLE_MPS_FALLBACK=0).
        s = self.input_size
        rng = np.random.default_rng(0)
        batch = rng.integers(0, 256, size=(16, s, s, 3), dtype=np.uint8)
        try:
            feats = self.encode_images(batch)           # also warms up kernels
            txt = self.encode_text(["self test"])
        except Exception as e:
            raise GpuUnavailable(f"GPU forward pass failed: {type(e).__name__}: {e}") from e
        if not np.isfinite(feats).all() or not np.isfinite(txt).all():
            raise GpuUnavailable("GPU produced NaN/Inf embeddings (try dtype='float32').")
        if feats.shape != (16, self.dim):
            raise GpuUnavailable(f"Unexpected embedding shape {feats.shape}.")

        # 3. Throughput. Far below expectation usually means the GPU is not really being used.
        t0 = time.perf_counter()
        n_rounds = 2
        for _ in range(n_rounds):
            self.encode_images(batch)
        ips = n_rounds * len(batch) / (time.perf_counter() - t0)
        result["images_per_sec"] = round(ips, 1)
        if self.device_name == "mps" and ips < config.MIN_EXPECTED_IPS_ON_GPU:
            self._warnings.append(
                f"Only {ips:.1f} images/sec in the self-test; the GPU may be throttled or not in use."
            )
        if self.device_name == "cpu":
            self._warnings.append("Running on CPU because device='cpu' was requested explicitly.")
        result["ok"] = True
        return result

    def diagnostics(self) -> dict:
        torch = self.torch
        d = {
            "backend": "pytorch-mps" if self.device_name == "mps" else "pytorch-cpu",
            "device": self.device_name,
            "chip": _chip_name(),
            "torch": torch.__version__,
            "mps_fallback_disabled": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0",
            "dtype": str(self.dtype).replace("torch.", ""),
            "model": f"{self.name}/{self.pretrained}",
            "dim": self.dim,
            "input_size": self.input_size,
            "self_test": self.self_test_result,
        }
        if self.device_name == "mps":
            try:
                d["gpu_memory_mb"] = round(torch.mps.current_allocated_memory() / 1e6)
            except Exception:
                pass
        return d


# ---------------------------------------------------------------------------
class FakeEmbedder:
    """Deterministic toy embedder: dims 0-2 are mean R/G/B, the rest is a hash of word tokens.

    Lets the whole pipeline (indexing, search, API) be tested without a GPU or model download.
    A query like "red" ranks predominantly-red images first.
    """

    name = "fake-color"
    pretrained = "none"
    dim = 16
    input_size = 32

    _COLORS = {"red": 0, "green": 1, "blue": 2}

    def __init__(self) -> None:
        self.self_test_result = {"ok": True, "images_per_sec": None, "warnings": ["FakeEmbedder: not a real model"]}

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        mean = pixels.reshape(len(pixels), -1, 3).mean(axis=1) / 255.0     # (B, 3)
        out = np.zeros((len(pixels), self.dim), dtype=np.float32)
        out[:, :3] = mean
        out[:, 3:] = 0.01                                                    # avoid zero vectors (black images)
        return _l2(out)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                if w in self._COLORS:
                    out[i, self._COLORS[w]] += 1.0
                else:
                    h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                    out[i, 3 + h % (self.dim - 3)] += 0.3
            if not out[i].any():
                out[i, 3] = 1.0
        return _l2(out)

    def diagnostics(self) -> dict:
        return {
            "backend": "fake", "device": "none", "chip": _chip_name(), "model": "fake-color",
            "dim": self.dim, "input_size": self.input_size, "self_test": self.self_test_result,
        }


def make_embedder(kind: str = "mobileclip", **kwargs) -> Embedder:
    if kind == "fake":
        return FakeEmbedder()
    if kind == "mobileclip":
        return MobileCLIPEmbedder(**kwargs)
    raise ValueError(f"unknown embedder {kind!r}")
