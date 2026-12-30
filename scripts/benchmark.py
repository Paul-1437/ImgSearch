"""Benchmark decode and GPU speed on a sample of YOUR images, and estimate full-index time.

    python scripts/benchmark.py /Volumes/MyDrive/Footage --n 1000
    python scripts/benchmark.py /Volumes/MyDrive/Footage --n 1000 --parity 100   # also fp16-GPU vs fp32-CPU check
    python scripts/benchmark.py /Volumes/MyDrive/Footage --model MobileCLIP2-B   # compare model sizes

Nothing is written to the drive.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from imgsearch import config  # noqa: E402
from imgsearch.decode import decode_one, init_worker  # noqa: E402
from imgsearch.scanner import scan  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--n", type=int, default=1000, help="sample size")
    ap.add_argument("--model", default=config.MODEL_NAME)
    ap.add_argument("--pretrained", default=config.PRETRAINED)
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--workers", type=int, default=config.DECODE_WORKERS)
    ap.add_argument("--parity", type=int, default=0, help="compare MPS fp16 vs CPU fp32 on this many images")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = ap.parse_args()

    print(f"Scanning {args.folder} ...", flush=True)
    t0 = time.time()
    files = list(scan(args.folder))
    print(f"  {len(files):,} images found in {time.time() - t0:.1f}s")
    if not files:
        print("No images found.")
        return 1
    random.seed(0)
    sample = random.sample(files, min(args.n, len(files)))
    exts: dict[str, int] = {}
    for f in sample:
        e = os.path.splitext(f.rel_path)[1].lower()
        exts[e] = exts.get(e, 0) + 1
    print("  sample formats:", dict(sorted(exts.items(), key=lambda kv: -kv[1])))

    # Load the model first so the real input size is known.
    from imgsearch.embedder import GpuUnavailable, MobileCLIPEmbedder

    try:
        emb = MobileCLIPEmbedder(args.model, args.pretrained, device=args.device, dtype=args.dtype)
    except GpuUnavailable as e:
        print(f"\nGPU ERROR: {e}")
        return 2
    print("\nGPU self-test:", json.dumps(emb.diagnostics()["self_test"]))

    # 1. Decode speed (cold cache: first touch of each file hits the drive).
    print(f"\n[1/3] Decoding {len(sample)} images with {args.workers} workers ...", flush=True)
    ctx = mp.get_context("spawn")
    arrays, ok = [], 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker) as pool:
        futs = [pool.submit(decode_one, str(args.folder / f.rel_path), f.rel_path, f.size, f.mtime_ns,
                            emb.input_size) for f in sample]
        failed = []
        for fut in futs:
            d = fut.result()
            if d.error:
                failed.append((d.rel_path, d.error))
            else:
                arrays.append(d.pixels)
                ok += 1
    decode_s = time.perf_counter() - t0
    decode_ips = ok / decode_s
    print(f"  {decode_ips:.1f} images/s decode+thumbnail ({ok} ok, {len(failed)} failed)")
    for path, err in failed[:5]:
        print(f"    failed: {path}: {err}")

    # 2. GPU speed on already-decoded data.
    print(f"\n[2/3] Embedding on {emb.device_name} ({args.dtype}), batch {args.batch} ...", flush=True)
    pixels = np.stack(arrays)
    emb.encode_images(pixels[: args.batch])                       # warm-up
    t0 = time.perf_counter()
    vecs = np.vstack([emb.encode_images(pixels[i:i + args.batch]) for i in range(0, len(pixels), args.batch)])
    gpu_s = time.perf_counter() - t0
    gpu_ips = len(pixels) / gpu_s
    print(f"  {gpu_ips:.1f} images/s on the GPU (dim {vecs.shape[1]})")

    # 3. Optional numerical parity against fp32 on the CPU.
    if args.parity and args.device == "mps":
        n = min(args.parity, len(pixels))
        print(f"\n[3/3] Parity: MPS {args.dtype} vs CPU fp32 on {n} images ...", flush=True)
        cpu = MobileCLIPEmbedder(args.model, args.pretrained, device="cpu", dtype="float32")
        # Cap each chunk at n: otherwise the last chunk overshoots when n is not a multiple of 16.
        ref = np.vstack([cpu.encode_images(pixels[i:min(i + 16, n)]) for i in range(0, n, 16)])
        assert ref.shape == vecs[:n].shape, (ref.shape, vecs[:n].shape)
        cos = (ref * vecs[:n]).sum(axis=1)
        print(f"  cosine similarity: min {cos.min():.4f}  mean {cos.mean():.4f}   "
              f"({'OK' if cos.min() > 0.99 else 'LOW - try --dtype float32'})")
    else:
        print("\n[3/3] Parity check skipped (use --parity 100 to run it)")

    # Summary
    pipeline_ips = min(decode_ips, gpu_ips)
    total = len(files)
    eta_min = total / pipeline_ips / 60
    print("\n==== Summary ====")
    print(f"decode:   {decode_ips:7.1f} img/s")
    print(f"GPU:      {gpu_ips:7.1f} img/s")
    print(f"pipeline: {pipeline_ips:7.1f} img/s  -> bottleneck: {'decode / disk' if decode_ips < gpu_ips else 'GPU'}")
    print(f"first full index of {total:,} images: ~{eta_min:.0f} min ({eta_min / 60:.1f} h)")
    print("(Decode and GPU overlap in the real indexer, so the estimate is the slower of the two. "
          "Decode used a cold disk cache; re-runs may be faster.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
