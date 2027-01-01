# ImgSearch — local photo search for Finder and Spotlight

After [installation](#1-install-under-your-own-account), start your local Qwen4 server and run:

```bash
imgsearch index "/Volumes/Photos/2026"
```

**This command writes photo metadata.** It scans supported images recursively, reuses matching photo records and cached observations, then runs local recognition only for misses. It creates an undo manifest before writing, appends visual keywords to Apple's `kMDItemKeywords` and stores the full observation in `com.imgsearch.recognition`. Anyone with access to the file can read that record. Image bytes, existing keywords, Finder tags and descriptions are preserved. Folder labels and related suggestions remain separate.

**Upgrading from the previous CLI?** Change old MobileCLIP scripts from `imgsearch index` to **`imgsearch clip-index`** before running them. The bare folder argument now publishes metadata without a prompt. `imgsearch search`, `tags`, `serve` and the HTTP `/index` route still use MobileCLIP. For recognition and cache updates alone, use `imgsearch vision index`.

### Try a small selection first

```bash
imgsearch index "/Volumes/Photos/2026" --dry-run --limit 20 --review
imgsearch index "/Volumes/Photos/2026" --limit 20
```

- `--dry-run` performs recognition and updates the working cache. It shows the proposed changes without writing photo attributes or creating a publication plan.
- `--review` also saves a private HTML report of flagged observations beside the cache. Warnings are advisory. Combine with `--dry-run` to inspect before publishing.
- `--offline` disables model requests **and still publishes** matching results. Add `--dry-run` for preview only.
- The standard profile uses `http://127.0.0.1:8000/v1`, `Qwen4-35B-A3B-oQ4h-mtp`, one worker, 1280 px JPEG quality 90 and automatic reasoning. Override with `--url`, `--model`, `--key-file`, `--revision` or `--concurrency 1..8`. URL and model environment variables also work. For the default endpoint, an editable installation can use a private, owner-only `.env` in the checkout when no explicit key file or environment key is set.

The JSON summary includes the run number, review numbers, skipped files, publication conflicts, searchable count and pending Spotlight checks. Each search check requires a keyword query to find the file and all expected visual keywords to appear in Spotlight metadata. Indexing can lag. An exit code of 2 means partial completion. Check skipped items, conflicts and pending searches. Rerunning skips matching publications, appends newly available visual terms to matching records and leaves conflicting records alone. Cache cleanup is separate.

Keep the entire private directory printed as `plan`. A run with no changes returns a null plan. Use the actual directory path in these commands. **Undo writes immediately** and should be done newest plan first.

```bash
imgsearch metadata verify --plan "/path/to/publication-directory"
imgsearch undo --plan "/path/to/publication-directory"
```

After interruption, verify any printed manifest before resuming. Use `metadata apply --plan PATH --yes` to complete a partial write or undo that plan. Numeric legacy plans still require `metadata undo --plan ID --yes` and their original database.

Use local vision recognition to prepare bilingual photo keywords for Finder and Spotlight. Recognition uses SQLite as a working cache for interrupted batches and review. After publication, the photo carries its recognition record and searchable keywords. Finder and Spotlight work with ImgSearch and the model stopped.

The separate MobileCLIP2-L/14 similarity workflow runs through PyTorch MPS on Apple Silicon. Each library keeps its image embeddings in SQLite. Similarity search runs in memory. The optional search API listens on `127.0.0.1` and requires a token.

## Start here on a new Mac or user account

Choose the workflow you need:

| Goal | Commands | Credentials |
|---|---|---|
| Generate bilingual descriptions and keywords | `vision check`, `vision index` | Your local vision server's API key, only if required |
| Search or review saved vision results | `vision runs`, `vision search`, `vision review` | None. You need the account's results database |
| Measure bilingual retrieval | `vision evaluate` | None. Uses a local run and private judgments |
| Check published photos | `metadata scan`, `metadata inspect` | None. Reads photo attributes directly |
| Review cache cleanup | `vision cache` | None. Checks photos against saved results |
| Recover a batch from trusted macOS photo attributes | `vision index --offline` | None. Match the model and settings used for the [saved records](#rebuild-observations-with-the-model-offline) |
| Search by visual similarity with MobileCLIP | `clip-index`, `search` | No vision key. See [MobileCLIP setup](#mobileclip-setup) |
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
python -m pip install -e .
imgsearch -h
```

If the file check fails, correct the folder before continuing. The last command should list the available commands without contacting a model. Create a fresh `.venv` for this account. For MobileCLIP, the optional HTTP server or tests, also run `python -m pip install -r requirements.txt`.

### 2. Connect to your local vision server

Start a trusted OpenAI-compatible vision server separately and make a vision-capable model available. Use the server's actual loopback URL. For example, for oMLX on port 8000:

```bash
export IMGSEARCH_VISION_URL=http://127.0.0.1:8000/v1
```

Both `index` and the advanced `vision` commands default to port 8000 and Qwen4. To save a different local profile, create `.imgsearch/model.json` under the checkout with the following structure. Command-line overrides take priority over environment variables, then the local file, then built-in defaults. Keep credentials in the private `.env` file or environment. The optional `serve` command cannot supply vision recognition.

```json
{"url": "http://127.0.0.1:8000/v1", "model": "Qwen4-35B-A3B-oQ4h-mtp"}
```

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
| No previous runs or database cannot be opened | The default database is `.imgsearch/vision.sqlite3` under the program folder. A clone contains no prior results. Older installations may have a database in `~/Library/Application Support/ImgSearch/`. Use `--database` to select it explicitly. Preserve legacy undo history. |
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

Successful results go to `.imgsearch/vision.sqlite3` under the program folder or a separate file selected with `--database`. Each run appends an observation with hashes, model ID and inference time. No photo metadata is written.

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
- Results commit after each image. Ctrl-C pauses the pass. Rerun the same command to start a new run that reuses matching batch results. Each file is hashed again to detect changes. On macOS, a matching version 2 photo record takes priority even when SQLite holds a different result. Earlier run observations remain intact. If the attribute is missing, invalid or incompatible, the indexer checks SQLite. Only a miss in both places triggers model discovery and the color check, unless you set `--offline`. After a server outage, successful responses from other active workers are saved before the run pauses. Cache keys include content, endpoint, model ID, revision, prompt, processing version and reasoning setting. Change `--revision` when replacing weights under the same ID. Single-image experiments are stored separately.
- The counter estimates new photos per minute from successful recognitions and time spent with requests in flight. Cached and restored photos advance progress without contributing samples. ETA shows `--` until the first fresh success and assumes remaining photos need recognition, so later cache hits can shorten the estimate. An unreadable image or two invalid answers produce a failed item and the scan continues. Exit 2 means partial results. Connection errors during inference retry after 5 and 20 seconds, then stop. Restart the server and rerun to resume.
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

## Evaluate bilingual search offline

Choose a run and judge a fixed selection of photos before checking the results. Keep the cases and report private. In this example only photos 1, 2 and 3 are scored. Photo 2 shows a bird on a branch. None shows a helicopter.

```json
{
  "run": 1,
  "numbers": [1, 2, 3],
  "cases": [
    {"en": ["bird", "branch"], "zh": ["鸟", "树枝"], "expected": [2]},
    {"en": ["helicopter"], "zh": ["直升机"], "expected": []}
  ]
}
```

```bash
python -m imgsearch vision evaluate --run 1 --cases ./cases.json
python -m imgsearch vision evaluate --run 1 --cases ./cases.json --mode keywords
```

Each phrase in a language must match, like repeated `--also`. Each selected photo outside `expected` counts as a negative unless listed in the case's optional `exclude` array. Omit `numbers` to require the entire original run. Missing observations stop evaluation. Copy the report's `identity` into the top level of the cases file to check the review numbers and image hashes on subsequent runs.

The command reads the saved observations without opening photos, contacting the model or modifying SQLite. The default `all` uses the same matching rules as `vision search`. Use `--mode no-folders` to remove folder hints, `visual-only` to search captions and visual terms, or `keywords` for the proposed visual terms alone. The latter uses CLI matching rules. Test actual Finder and Spotlight indexing separately.

The JSON report includes extra and missed photo numbers for each language. Precision and recall pool query–photo matches across cases. Undefined ratios are null. `hit_at_10` measures how often a positive query finds at least one expected photo among the first ten in scan order. `correct_empty` counts successful negative queries. `same_files` counts bilingual pairs with identical results, including identical misses. Reserve other photos for independent testing and keep paired formats from the same capture together.

## Check publication and reclaim verified cache entries

```bash
python -m imgsearch metadata scan "/Volumes/Photos/Pilot"
python -m imgsearch vision cache "/Volumes/Photos/Pilot"
```

`metadata scan` walks the current folder without SQLite, credentials or a model. It reports a state per photo and final counts. Exit 2 means at least one photo needs attention. A missing recognition record is `pending` even if the photo has keywords. A valid record matching the image with missing owned or current visual keywords is `published`. A matching record with complete keywords is `verified`. This checks the attributes. Confirm searchability separately in Finder and Spotlight.

`vision cache` previews cleanup across historical runs under the stored folder paths. Its state counts cover run entries, so a photo can appear several times. Only verified entries matching the cached observation, profile, image and inference details qualify. Changed, unstable, unavailable, linked, invalid, legacy, failed, different and pending entries stay in the cache. A moved file can pass a direct scan while its old path remains unavailable. Shared results stay until the last reference is removed.

Stop indexing and publication and keep the drive connected. Review the preview, then repeat `vision cache` with `--confirm TOKEN` to recheck and remove eligible entries. This removes their review and search history. It leaves photos and undo plans untouched. Keep backups, especially before undo or transferring photos to storage that may strip extended attributes.

## Clear all batch recognition for a folder, including unpublished results

Both `vision clear` and `vision cache` print a separate success message to stderr after the JSON report on stdout. A successful preview leaves the cache unchanged.

Stop indexing first. Preview the scope with the existing folder path. This reads the vision database without changing it.

```bash
python -m imgsearch vision clear "/Volumes/Photos/Pilot"
```

Check the resolved folder, run numbers, distinct photo paths and record count across runs. To permanently remove those records, repeat the same command with `--confirm TOKEN` using the returned confirmation code. A changed selection requires another preview. Back up the database first if you may need to restore results.

Clearing matches stored paths recursively across all vision batch runs, including failed records. It keeps original run IDs and selection counts, marking affected runs `trimmed` or `cleared`. Cache entries referenced outside the folder remain available, so identical copies can still get cache hits on reindexing. Single-image experiments have no stored folder path and are excluded. Photos, published keywords, publication plans and undo history, exported HTML and the separate MobileCLIP index are unchanged.

## Publish reviewed Spotlight keywords on macOS

Start on disposable copies. Review captions and keyword chips for misplaced attributes, guesses and mistranslations. Use the review numbers to select photos. This example selects photos 1 and 3 from vision run 1.

```bash
python -m imgsearch metadata preview --run 1 --only 1 3 --manifest ./pilot-undo
```

Preview reads the cache and creates a new private directory containing a versioned plan and one file per proposed change. Without `--manifest`, it creates a unique directory beside the cache. Keep the entire directory private and backed up. Omitting `--only` includes every eligible item. Check the paths, additions and skipped files. Use the returned **plan** path for the following commands. Apply and undo modify file attributes. They are separate from indexing.

```bash
python -m imgsearch metadata apply --plan ./pilot-undo --yes
python -m imgsearch metadata verify --plan ./pilot-undo
# To reverse this publication later
python -m imgsearch metadata undo --plan ./pilot-undo --yes
```

Directory plans work without SQLite. Use only trusted plans. Moving a plan directory is safe, but a moved or replaced photo requires review. Legacy numeric plans still use the original SQLite database. Keep it for those plans. To take an independent snapshot, use `metadata export --plan 1 --manifest ./legacy-undo` with the actual numeric ID. The two copies do not synchronize. Use one journal consistently and undo newer plans first.

By default publication appends visual keywords and stores a recovery record on each photo. Use `--no-record` for keywords alone. Finder tags are untouched.

For a reviewed selection, add `--with-description` to preview English and Chinese captions in Apple's `kMDItemDescription`. An existing description in the attribute or Spotlight skips that photo. Check embedded metadata separately because Spotlight can omit it.

New publication plans include one custom extended attribute by default, `com.imgsearch.recognition`. Version 2 includes the full observation (including uncertainty and related phrases), original inference time and attempt count, model ID, image SHA-256, cache key, keywords added by this plan and a checksum. The recognition payload excludes paths, endpoint, credentials and folder context. Anyone with file access may read it. The checksum detects damage but does not authenticate the author. Existing records are protected unless you explicitly request a matching record refresh. A photo with an existing description can be previewed separately without `--with-description`. The explicit `--with-record` flag remains supported. Existing plans are unchanged.

```bash
python -m imgsearch metadata preview --run 1 --only 1 --with-description
# Review the plan before using the apply command above.
python -m imgsearch metadata inspect "/path/to/photo.jpg"
```

Inspect reads attributes directly without SQLite or a model. The hash check compares image bytes only. Attributes may be stripped during transfer. Verify actual Spotlight searches separately. A partial multi-field write is reported as a conflict during verification. Repeat apply to finish or undo to roll back after checking the file.

### Bilingual visual keywords

Search and publication retain original keywords and add standard English and Chinese pairs for recognized phrases. For example, “night cityscape” adds “night view” and “夜景”. “Overcast sky” also matches “cloudy sky” and “多云天空”. The reverse does not imply overcast weather. Rules match complete visual keywords and leave the saved observation, folder labels and related suggestions separate. Coverage is limited to the vocabulary in `search_terms.py`. Spotlight can match additional text, so compare returned files in both languages.

Visual terms also include streetlight synonyms and selected accessories explicitly named in subject labels or affirmative person attributes, such as “wearing sunglasses”. Two individually described people add a related search hint only. CLI searches distinguish birds from bird’s-eye views and bare trees from bare branches. These filters do not control macOS search tokenization.

Existing attributes stay unchanged as the vocabulary evolves. A photo missing newly proposed visual terms stays in the cache. For already published photos, use `metadata preview --run 1 --refresh-record` with the original run ID. Review the additions and skipped files. Unchanged photos are skipped. A refresh requires the matching version 2 observation, profile, image and all previously added terms. It appends keywords and updates their ownership in the record. Undo the newest plan first to restore the previous record and keyword bytes.

### Rebuild observations with the model offline

After applying a plan containing version 2 records, select a new database and the same recognition profile, including the model ID, loopback URL, revision and reasoning settings. The URL is used only to match the profile in offline mode.

```bash
python -m imgsearch vision index "/Volumes/Photos/Pilot" --offline --database ./recovered.sqlite3
```

The scan hashes each photo. It reports `cached` for SQLite hits, `restored` for observations read from verified photo records, `ok` for fresh inferences and `failed` for misses or errors. `--offline` never opens a model client. Missing, stale, malformed and version 1 records without a matching SQLite entry produce a partial run (exit 2), while successful recoveries remain usable. Normal indexing can run inference on misses. The scan never changes photo attributes.

Search and review use the new run ID and the current folder context. Spotlight fields alone cannot recover the full observation. Keep the original database for legacy numeric undo plans, previous run snapshots and results that were never published. Clearing SQLite does not remove photo records, so a later scan may restore them.

### Publication safeguards

The preview skips unexpected attribute formats and additional keywords exposed by Spotlight. Spotlight can lag or omit embedded IPTC/XMP, so check representative copies before using originals. Verification checks file identity, photo hash and exact attribute bytes. Check Finder and Spotlight searches separately after indexing catches up.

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
imgsearch clip-index /Volumes/YourDrive/Footage              # resumable; Ctrl-C is safe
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
* **Skips what it can't trust:** files changed since indexing (re-run `clip-index`), symlinks, paths outside the folder.
* Tags only reach Finder search if Spotlight indexes the volume; `selftest` reports this.
* macOS only (the commands exit with a clear message elsewhere). Writing tags changes the files' metadata
  but not their contents or modification time, so the incremental indexer does not re-embed them.

## Where things live

| What | Where |
|---|---|
| Vision cache and legacy numeric undo plans | `.imgsearch/vision.sqlite3` |
| Local model settings and credentials | `.imgsearch/model.json` and `.env` |
| New undo manifests and automatic review reports | `.imgsearch/publication-*/` and `.imgsearch/review-*.html` beside the default database |
| New MobileCLIP indexes | `.imgsearch/libraries/<folder key>/index.sqlite` |
| MobileCLIP thumbnails and model downloads | `.imgsearch/thumbs/` and `.imgsearch/models/` |

Paths are relative to the program folder, independent of the current shell directory. Use an editable installation in a private writable checkout. Git ignores `.imgsearch/` and `.env`. Back them up securely before replacing the checkout or cleaning ignored files. Qwen4 weights remain managed by the external local model server. Photo attributes stay on the photos.

New MobileCLIP indexes use the resolved library path and directory identity. A renamed library may need a new index. Legacy `<library>/.imgsearch/index.sqlite` files are still opened in place to preserve their tag undo history.

The index records model name + pretrained tag + embedding dimension. Opening it with a different
model is refused (HTTP 409) until you re-index with `reset`.

## Clearing MobileCLIP caches

Stop `serve` and `clip-index` before removing disposable thumbnails. Keep the SQLite indexes for tag undo. Removing downloaded MobileCLIP weights can trigger another download. Never delete the whole program data directory to clear a cache. Check a tag survived with `mdls -name kMDItemUserTags /path/to/photo.jpg`.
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
