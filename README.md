# imgsearch — local photo search and Finder tagging

Use the command line to index photographs, search by meaning and apply Finder tags. MobileCLIP2-L/14 runs through PyTorch MPS on Apple Silicon. Each library keeps its image embeddings in SQLite. Search runs in memory. The optional search API listens on `127.0.0.1` and requires a token.

## Start here on a new Mac or user account

Choose the workflow you need:

| Goal | Commands | Credentials |
|---|---|---|
| Generate bilingual descriptions and keywords | `vision check`, `vision index` | Your local vision server's API key, only if required |
| Search or review saved vision results | `vision runs`, `vision search`, `vision review` | None. You need the account's results database |
| Search by visual similarity with MobileCLIP | `index`, `search` | No vision key. See [MobileCLIP setup](#mobileclip-setup) |
| Connect an app to ImgSearch's optional HTTP API | `serve` | Separate `X-Token` printed by `serve` |

### 1. Install under your own account

Use Terminal on an Apple Silicon Mac with Python 3.10 or newer. Python 3.13 was used for testing. For a fresh checkout with Git installed:

```bash
git clone https://github.com/Paul-1437/ImgSearch.git "$HOME/ImgSearch"
cd "$HOME/ImgSearch"
```

Already cloned or downloaded the source ZIP? Skip the clone. Unzip if necessary, type `cd ` with a trailing space, drag the extracted project folder into Terminal and press Return. **Use the folder containing `requirements.txt`**, one level above the inner `imgsearch` package.

```bash
pwd
ls README.md requirements.txt imgsearch/__main__.py
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m imgsearch -h
```

If the file check fails, correct the folder before continuing. The last command should list the available commands without contacting a model. Create a fresh `.venv` for this account.

### 2. Connect to your local vision server

Start a trusted OpenAI-compatible vision server separately and make a vision-capable model available. Use the server's actual loopback URL. For example, for oMLX on port 8000:

```bash
export IMGSEARCH_VISION_URL=http://127.0.0.1:8000/v1
```

For a server on port 1234 use `http://127.0.0.1:1234/v1`. ImgSearch defaults to port 1234. Running `python -m imgsearch serve` starts the optional search API and cannot supply vision recognition.

### 3. Verify the connection before indexing

These examples assume a local server without authentication. If your server requires a key, set `IMGSEARCH_VISION_KEY` in your environment before continuing. No `.env` file is required.

```bash
python -m imgsearch vision status
```

Copy an exact ID from the returned `models` list. Replace the example below if your ID differs. The color check uses two generated images and sends no personal photos.

```bash
export IMGSEARCH_VISION_MODEL='Qwen4-35B-A3B-oQ4h-mtp'
python -m imgsearch vision check
```

Look for `"color_check": "pass"`. Continue to [Run a read-only pilot](#run-a-read-only-pilot) for a resumable folder scan. To test one photo separately, substitute its actual path:

```bash
python -m imgsearch vision analyze "/Volumes/Photos/example.ARW"
```

### Returning in a new Terminal window

Repeat the directory, activation and export commands with your own path, URL and model ID. You do not need to reinstall the packages.

```bash
cd "$HOME/ImgSearch"
source .venv/bin/activate
export IMGSEARCH_VISION_URL=http://127.0.0.1:8000/v1
export IMGSEARCH_VISION_MODEL='Qwen4-35B-A3B-oQ4h-mtp'
python -m imgsearch vision runs
```

### Troubleshooting a new account

| Symptom | What to check |
|---|---|
| `No module named imgsearch` or a missing dependency | Run from the project root. Activate this account's virtual environment and use `python -m pip install -r requirements.txt`. |
| HTTP 401 or 403 | Check the model server’s access settings and the `IMGSEARCH_VISION_KEY` environment variable. |
| Server unavailable or model missing | Check that the server is running under an accessible account, verify the port and `/v1`, then repeat `vision status`. |
| Color check fails | Confirm the selected model supports image input. Check the server's model and reasoning settings. |
| No previous runs or database cannot be opened | Each macOS account has its own `~/Library/Application Support/ImgSearch/vision.sqlite3`. A fresh account has no runs until its first batch. A clone contains no prior results. Use `--database` consistently if using a separate authorized database. Preserve the original for undo. |
| Photo folder inaccessible | Verify the drive is mounted and that the current account and Terminal have permission to read the folder. |

## Command help

Run `python3 -m imgsearch -h` for the full command list. Append `-h` or `--help` to a group or individual command for its options. Help does not open a library or contact the model server.

```bash
python3 -m imgsearch vision -h
python3 -m imgsearch vision search -h
python3 -m imgsearch metadata verify -h
python3 -m imgsearch tags undo -h
```

## Local vision recognition

`python -m imgsearch vision benchmark sample.rw2 sample.arw` tests the listed images in order. Repeat a path for warm runs. The report includes preparation and inference times, attempts and overall photos per minute, excluding the initial color check. No benchmark observations are saved. The command stops on the first image that fails validation twice.

Use a trusted local server. The client accepts loopback HTTP only, ignores environment proxies and refuses redirects. The server controls its own logging and network behavior.

ImgSearch requests disabled thinking for Qwen4 model IDs by default. Use `--reasoning server` to restore server defaults for a request, or `--reasoning off` to request disabled thinking with a different compatible model. This only affects ImgSearch vision requests.

`check` sends generated red and blue images with the same question. `analyze` repeats this check before sending one full-frame JPEG (up to 1280 pixels, EXIF removed). RAW files use the embedded preview. The model must return JSON with English and Chinese captions, subjects, relationships, photographic details and uncertainties. Invalid responses get one retry. Structure checks cannot guarantee factual accuracy.

Successful results go to `~/Library/Application Support/ImgSearch/vision.sqlite3` or a separate file selected with `--database`. Each run appends an observation with hashes, model ID and inference time. No photo metadata is written.

## Run a read-only pilot

Use the URL and model you verified in step 3. Replace the example folder with a small folder of your own photos. This reads the photos and saves results to local SQLite without writing photo metadata.

```bash
python -m imgsearch vision index "/Volumes/Photos/Pilot" --limit 5
python -m imgsearch vision runs
```

Find the new run ID in the output. Use it in place of `1` below. Review and search work offline.

```bash
python -m imgsearch vision review --run 1 --output pilot.html
python -m imgsearch vision search --run 1 "bridge"
```

Add `--compact` to `vision index` for 640-pixel full-frame previews, short captions and bilingual keywords. This mode omits detailed subject and relationship analysis. It checks that keywords include both Latin and Chinese characters, but terms may still need translation or correction. Compact and standard runs use separate cache entries. oMLX memory rejections during image analysis retry after 25 and 60 seconds, then pause if memory is still unavailable.

Review shows failures first, then results with warning signs (validation retries, speculative captions or missing English/Chinese coverage), then remaining results with a nonempty uncertainty list. These checks cannot detect every factual mistake. Standalone notes about unknown locations, times of day, building names and generic plant or bird species are kept in debug. Specific guesses, other uncertainties and accuracy warnings remain flagged. Filtering only affects the HTML report. Search, stored observations and publication selection still use the full run.

Use `--debug` for every processed item, including cached results, with expandable full JSON for successful results. Use `--failed-only` for failures alone. Keep reports private because they embed thumbnails and captions. Choose a new filename for each export. Review works with the server stopped. Connect the source drive to generate thumbnails.

```bash
python -m imgsearch vision review --run 1 --debug --output pilot-all.html
```

- The scan includes nested folders and skips hidden files, symlinks and recognized photo-library bundles. The limit selects the first N files in scan order. Omit it for the whole folder. Use a representative pilot folder before scaling up.
- Results commit after each image. Ctrl-C pauses the pass. Rerun the same command to start a new run that reuses matching batch results. Each file is hashed again to detect changes. A fully cached run needs no server or API key, but still requires the same model ID and endpoint. The first cache miss triggers model discovery and the color check. After a server outage, successful responses from other active workers are saved before the run pauses. Cache keys include content, endpoint, model ID, revision, prompt, processing version and reasoning setting. Change `--revision` when replacing weights under the same ID. Single-image experiments are stored separately.
- The counter reports new inferences per minute and an ETA based on all files processed. A mostly cached start can underestimate the remaining time. An unreadable image or two invalid answers produce a failed item and the scan continues. Exit 2 means partial results. Connection errors during inference retry after 5 and 20 seconds, then stop. Restart the server and rerun to resume.
- On macOS the batch uses `caffeinate -i` during processing unless you pass `--allow-sleep`. Keep the Mac powered and the lid open. This does not prevent manual sleep, restart or a disconnected drive.

## Standard recognition with folder context

Standard mode keeps the whole frame up to 1280 pixels and asks for structured subjects, relationships, bilingual visual keywords and separate related search phrases. Search runs locally on SQLite with the model offline. After changing folders, index again to refresh paths. Matching observations can be reused independently of their folder labels.

```bash
python -m imgsearch vision index "/Volumes/Photos/" --context-root "/Volumes/Photos/" --concurrency 8
python -m imgsearch vision search --run 1 "bridge" --also "water"
python -m imgsearch vision search --run 1 "river"
python -m imgsearch vision search --run 1 "river" --no-folders
python -m imgsearch vision search --run 1 "river" --visual-only
```

Use the actual run ID. The indexed folder name and nested folders supply local context. An optional ancestor passed as `--context-root` includes additional labels up to that boundary. Paths stay out of model prompts. Exact folder names and selected bilingual aliases are searchable, including Chicago, Evanston, 云南 and DJI. Treat folders as unverified hints. They never change the model request, cache identity, captions, visual keywords or related suggestions. Even a folder named River cannot suppress an image-derived sea association. Use `--no-folders` to exclude folder matches, or `--visual-only` for just captions and visual keywords. Both filters apply to every `--also` phrase. Bilingual flower and building associations improve offline retrieval without changing saved observations. A search for 花 alone excludes incidental text such as 花纹. Search for 花园 explicitly to find gardens.

Search reports matching sources. Use repeated `--also` filters to require terms across different sources. Most terms match substrings. Short water terms use narrower matching to avoid matching sea in seagull. For ambiguous open water, related phrases can include both river and sea. Recognized explicit water types narrow those associations. The original captions and visual keywords remain separate. Offline review displays the three keyword groups. To propose publishing the extra terms, pass `--include-folders` and/or `--include-related` to `metadata preview`. Review the terms before applying, since Spotlight treats every published term equally. There is no 12-term cap on standard publication.

Both `vision index` and `vision benchmark` accept `--concurrency 1` through `8` (default 1). Match the server's saved request limit. Workers share an HTTP client, deduplicate in-flight content, and commit results individually on the coordinator thread. Per-image numbers stay in scan order even when requests complete out of order. oMLX memory rejections during parallel indexing drain outstanding work and retry at one request at a time. The benchmark keeps the requested concurrency and surfaces errors. Higher concurrency can increase latency and memory use. Ctrl-C can wait for in-flight requests to return.

## Clear batch recognition for a folder

Stop indexing first. Preview the scope with the existing folder path. This reads the vision database without changing it.

```bash
python -m imgsearch vision clear "/Volumes/Photos/Pilot"
```

Check the resolved folder, run numbers, distinct photo paths and record count across runs. To permanently remove those records, repeat the same command with `--confirm TOKEN` using the returned confirmation code. A changed selection requires another preview. Back up the database first if you may need to restore results.

Clearing matches stored paths recursively across all vision batch runs, including failed records. It keeps original run IDs and selection counts, marking affected runs `trimmed` or `cleared`. Cache entries referenced outside the folder remain available, so identical copies can still get cache hits on reindexing. Single-image experiments have no stored folder path and are excluded. Photos, published keywords, publication plans and undo history, exported HTML and the separate MobileCLIP index are unchanged.

## Publish reviewed Spotlight keywords on macOS

Start on disposable copies. Review captions and keyword chips for misplaced attributes, guesses and mistranslations. Use the review numbers to select photos. This example selects photos 1 and 3 from vision run 1.

```bash
python -m imgsearch metadata preview --run 1 --only 1 3
```

Preview saves a plan in the vision database and prints the exact paths, existing keywords, additions and skipped files. Omitting `--only` includes every eligible item. Check all proposed additions. Use the returned **plan** number for the following commands. Apply and undo modify file attributes. They are separate from indexing.

```bash
python -m imgsearch metadata apply --plan 1 --yes
python -m imgsearch metadata verify --plan 1
# To reverse this publication later
python -m imgsearch metadata undo --plan 1 --yes
```

Keep the SQLite database for undo. Use the same `--database` path throughout if overriding the default. Publication appends only keywords. Existing descriptions and Finder tags are untouched. The preview skips unexpected attribute formats and additional keywords exposed by Spotlight. Spotlight can lag or omit embedded IPTC/XMP, so check representative copies before using originals. Verification checks file identity, photo hash and exact attribute bytes. Check Finder and Spotlight searches separately after indexing catches up.

Writes are journaled before modification. After interruption, verify to reconcile recorded intent, then repeat apply or undo. Conflicts such as moved files, later edits or unavailable volumes require review. Never edit the library concurrently with publication.

## Check Spotlight on one image (macOS)

```bash
python -m imgsearch metadata selftest "/Volumes/Photos/example.RW2" --timeout 15
```

Use a writable, indexed folder with room for four temporary copies. The command reads the original and creates a temporary folder beside it. It tests keywords, description and both together against an unmodified control. It restores the two attributes on each test copy, verifies the image hash and removes the folder on normal exit. Avoid synced folders if you do not want temporary copies uploaded.

Add `--persistence` to the command to test a combined bilingual write, rename the copy, request file-level reimport with `mdimport` and query again. A match after the request does not prove Spotlight finished rebuilding the record. This check uses `mdfind` and does not open either search window.

Add `--existing-keyword "樱花" --existing-description "red coat"` to check known phrases before the write and after undo. Either option works alone. Use simple phrases without punctuation. Reports include the macOS version, image extension, mount path, filesystem and indexing status.

JSON reports field-specific mdfind matches and disappearance after undo. Each search phase waits up to the timeout plus any in-flight query. Exit codes are 0 for success, 1 for failure and 2 for pending indexing. A pending search cannot confirm removal. Finder and Spotlight window behavior still needs manual verification.

## MobileCLIP setup

Complete step 1 above. MobileCLIP does not require `.env` or a vision server. Its first run may download model weights.

```bash
python -m imgsearch selftest          # loads the model, runs the GPU self-test, prints diagnostics
```

`selftest` exits non-zero with a one-line reason if the GPU is unusable. There is **no silent CPU
fallback**: `PYTORCH_ENABLE_MPS_FALLBACK=0` is forced, every weight is checked to be on `mps`, a
real forward pass must succeed with finite output, and throughput is measured. CPU is only used if
you pass `--device cpu` yourself.

## 1. Benchmark first (recommended)

```bash
python scripts/benchmark.py /Volumes/YourDrive/Footage --n 1000 --parity 100
```

Reports decode speed (full pipeline incl. thumbnails), GPU speed, which one is the bottleneck, an
estimate for a full first index, and fp16-GPU vs fp32-CPU cosine parity (want min > 0.99; if low,
use `--dtype float32`). Try `--model MobileCLIP2-B` to compare against a smaller variant.

## 2. Use it

```bash
python -m imgsearch index  /Volumes/YourDrive/Footage          # resumable; Ctrl-C is safe
python -m imgsearch search /Volumes/YourDrive/Footage "golden hour over water" -k 10
python -m imgsearch search /Volumes/YourDrive/Footage "crowd" --camera "ILCE" --date-from 2024-06-01 --per-folder-cap 2
python scripts/smoke.py    /Volumes/YourDrive/Footage "sunset"  # same HTTP path the app uses
```

`--embedder fake` runs everything with a tiny colour-based stand-in (no model download) — handy
for trying the API or the UI.

## Finder tags (so photos are searchable in Finder)

Finder tags are extended attributes on the files, indexed by Spotlight, so Finder's `tag:Beach` search,
the sidebar and Smart Folders work with no app running. `imgsearch` fills them from the embeddings it
already has: no image is decoded again and the GPU only embeds your handful of tag phrases. The slow part
is writing attributes to the drive.

```bash
python -m imgsearch tags selftest /Volumes/YourDrive/Footage      # 1. can this drive take tags? is Spotlight on?
python -m imgsearch tags preview  /Volumes/YourDrive/Footage --vocab vocab.example.txt --html preview.html
python -m imgsearch tags apply    /Volumes/YourDrive/Footage --vocab vocab.example.txt     # asks first
python -m imgsearch tags status   /Volumes/YourDrive/Footage
python -m imgsearch tags undo     /Volumes/YourDrive/Footage --run 1                       # or --tag Beach / --all
```

* **`preview` writes nothing.** It lists images per tag and flags tags that match nothing or too much; `--html`
  makes a contact sheet of the weakest accepted and strongest rejected photos per tag, which is the fastest way
  to judge a threshold. A tag is given when its similarity clears a floor: `--min-score` for all tags, or
  `@ 0.27` on a vocabulary line for one tag. Adding a line to the vocabulary file adds a tag. `--z-min` is an
  optional extra gate that is **off by default** because it suppresses common tags (people, outdoors).
* **Your own tags are safe.** Existing tags (colours included) are kept byte-for-byte; a tag already on a file
  is never recorded as ours, so `undo` can only remove what `apply` added.
* **Crash-safe record.** Each batch is recorded in the index (`tag_applied`, keyed by path, so it survives a
  model reset and follows moves) and committed *before* the attributes are written.
* **Skips what it can't trust:** files changed since indexing (re-run `index`), symlinks, paths outside the folder.
* Tags only reach Finder search if Spotlight indexes the volume; `selftest` reports this.
* macOS only (the commands exit with a clear message elsewhere). Writing tags changes the files' metadata
  but not their contents or modification time, so the incremental indexer does not re-embed them.

## Where things live

| What | Where |
|---|---|
| Index (SQLite, WAL) | `<chosen folder>/.imgsearch/index.sqlite` — travels with the drive |
| Thumbnails (384 px JPEG) | `~/Library/Application Support/ImgSearch/thumbs/<library id>/` (internal disk) |
| Paths | stored relative to the chosen folder, so renaming/remounting the drive is fine |

The index records model name + pretrained tag + embedding dimension. Opening it with a different
model is refused (HTTP 409) until you re-index with `reset`.

## Clearing caches and the database

Finder tags live **on the files** (extended attributes), not in the index, so deleting everything below
leaves your tags and Finder search untouched. What you lose is the app's record of which tags it added
(so `tags undo` stops working) and semantic search until you re-index.

```bash
# Optional but tiny: keep a plain-text record of what was tagged, so you can still undo by hand later
sqlite3 /Volumes/YourDrive/Footage/.imgsearch/index.sqlite \
  "select rel_path, tag, run_id from tag_applied" > ~/imgsearch-tags-applied.tsv

# 1. Stop any running `imgsearch serve` / `index` first.
# 2. Thumbnail cache (internal disk; pure cache, always safe to delete)
rm -rf ~/Library/Application\ Support/ImgSearch/thumbs
# 3. The index/database (hidden folder on the drive: index.sqlite plus its -wal/-shm files)
rm -rf /Volumes/YourDrive/Footage/.imgsearch
```

Do not delete the downloaded model (`~/.cache/huggingface/hub`) unless you want to free the space; it
re-downloads on the next run. Check a tag survived with `mdls -name kMDItemUserTags /path/to/photo.jpg`.
Re-indexing after a clean start creates a fresh index; running `tags apply` again then finds the tags
already present and will not claim them, so `tags undo` can no longer remove them.

## Optional HTTP search API

Start: `python -m imgsearch serve` prints one line on stdout, then serves:

```
IMGSEARCH_LISTENING {"host": "127.0.0.1", "port": 53211, "token": "..."}
```

Poll `GET /health` (no token) until it answers. Every other request needs header `X-Token: <token>`.
For `GET /thumb/{id}` and `GET /image/{id}` the token may instead be given as `?token=` so image
views that cannot set headers still work. Requests with a non-loopback `Host` header are rejected.

| Method & path | Purpose |
|---|---|
| `GET /status` | model state (`loading`/`ready`/`error` + exact reason), GPU diagnostics, library counts, indexing progress (`phase`, `done`, `total`, `images_per_sec`, `gpu_busy_pct`, `eta_seconds`, `errors`) |
| `POST /library/open` `{"path"}` | open an existing index for searching (no indexing) |
| `POST /index` `{"path","reset"?}` → 202 | open + start/resume indexing in the background (409 if already running) |
| `POST /index/cancel` | stop; progress is committed and resumable |
| `POST /search` | `{"query":"..."}` **or** `{"like_id":123}`, plus `k`, `date_from`, `date_to`, `camera`, `folder`, `per_folder_cap` → `{"hits":[{id,score,rel_path,width,height,taken_at,camera}], "took_ms", "searched"}` |
| `GET /thumb/{id}` | cached thumbnail (JPEG) |
| `GET /image/{id}` | original file, served by id (path validated against the folder) |
| `GET /info/{id}` | metadata + `abs_path` (for "Reveal in Finder") |
| `GET /errors` | files that could not be decoded |

Search works while indexing runs (new images appear every few seconds).

## Behaviour worth knowing

* **Allow-list**: still-image extensions only (videos excluded). Skips `.DS_Store`, `._*`, `.Trashes`,
  `.photoslibrary` bundles, etc. (see `config.py`).
* **Incremental**: keyed on relative path + size + mtime. Moves/renames (unique size+mtime match) keep
  their id and are not re-embedded; deleted files are removed. Unreadable files are remembered and not
  retried until they change.
* **Safety**: if a scan finds 0 images but the index has entries (drive half-mounted), nothing is deleted.
  Commits are batched in WAL mode, so an accidental eject loses at most the last batch.
* **Decoder crashes** (native library segfault on a corrupt file) are isolated: in-flight files are retried
  one by one, the culprit is recorded as an error, everything else is indexed.
* **RAW** uses the embedded JPEG preview (needs `rawpy`); **HEIC/HEIF/HIF** (Sony `.hif`) needs `pillow-heif`.
* **The index file is treated as untrusted** (it sits on a removable drive): served paths are validated and
  must stay inside the chosen folder.
* Progress `gpu_busy_pct` near 100 means GPU-bound; low means decode/disk-bound.

## Tests

```bash
pip install pytest httpx && python -m pytest tests -q
```

Tests use the fake embedder, so they cover scanning, planning, indexing, search, the API and failure
handling — but **not** the real model or MPS (see below).

## Not verified on real hardware

This was developed and tested on Linux without a GPU. The following are unverified until you run
`selftest` / `benchmark.py` on your Mac: loading `MobileCLIP2-L-14` / `dfndr2b` via open_clip, MPS
fp16 numerics, real throughput, and the HEIC/RAW decode paths. For Finder tags, the real xattr calls and
Spotlight pickup (`tags selftest`), and how well the default thresholds suit the real model.
