# Kokoro Audiobook Generator

A Python script that reads a text file aloud — a whole book if you want — and saves it as one MP3. It uses Kokoro, an open-source text-to-speech model, and runs on your own computer.

Jump to: [Getting started](#getting-started) · [How it works](#how-it-works) · [Reference](#reference)

# Getting started

You need a plain `.txt` file with only the text you want read, in order — [Calibre](https://calibre-ebook.com/) can convert an ebook to one.

```bash
pip install -r requirements.txt
python3 kokoro-audiobook-generator.py input.txt
```

You'll get a new folder in the directory you ran it from, named like `input_audio_20261206_084526/`, with `input.mp3` inside. The first run downloads the voice model from Hugging Face, so you'll need an internet connection that time.

On my machine a 972-word sample (about 5 minutes of audio) took about 17 seconds.

# How it works

Text-to-speech models can only handle a short passage at a time, so a novel has to be cut into pieces, spoken piece by piece, and stitched back together. Cut mid-sentence and you can hear every seam — the pitch and rhythm jump.

1. The script loads the text file and flattens all the odd spacing and line breaks, so it sees one clean stream of words.

2. NLTK, a language toolkit, works out where sentences begin and end. It knows the period in "Mr. Smith" doesn't end a sentence, which a naive "split on periods" rule gets wrong.

3. Kokoro first converts words into phonemes, the individual sounds of speech, and it has a hard limit of 510 phonemes per piece. Past that, Kokoro has to break the text up itself, and if it can't find a place to break, it cuts the end off and that audio is lost. So the script counts every sentence in phonemes, not characters or words, to know how much fits in a piece.

4. Sentences are grouped, in order, into chunks that stay under the limit — 480 phonemes by default, which leaves a bit of margin. Whole sentences stay together wherever possible, so each one gets natural phrasing.

5. Now and then a single sentence is too long on its own. The script looks for the best place to break it: a colon, then a semicolon, then a comma, as close to the middle as it can get. If none of those work, it breaks at a space. If a stretch of text can't be split at all (a very long web address, say), it prints a warning, because that bit may get cut off when it's spoken.

6. Before any audio gets made, the script glues all the chunks back together and compares them to the original text, ignoring spacing and capitalization. If they don't match, it stops, so a splitting bug can't quietly drop a paragraph. This only checks the text — it can't tell whether every chunk actually got spoken.

7. Chunks are voiced one at a time and added to a single growing MP3. The file is written as it goes, so the audio for the whole book never has to sit in memory.

# Reference

## Requirements

Kokoro does the speech, NLTK splits the sentences and `soundfile` writes the MP3.

I tested on Python 3.10. `requirements.txt` pins the packages the script imports directly (`kokoro`, `nltk`, `numpy`, `soundfile`, `tqdm`) at the versions I tested; `torch` and `misaki` come in via `kokoro`.

The first run downloads the Kokoro weights and voice from Hugging Face and the NLTK `punkt_tab` data. Both get cached.

## Usage

```bash
python3 kokoro-audiobook-generator.py INPUT.txt [options]
```

| Option | Default | What it does |
|---|---|---|
| `--voice NAME` | `af_sky` | Kokoro voice to use (e.g. `af_heart`; see the Kokoro model's voice list) |
| `--max-phonemes N` | `480` | Max phonemes per chunk. Must be 1 to 510 (Kokoro's hard limit) |
| `--wpm N` | `160` | Words per minute, used only for the "estimated reading time" in the summary |
| `--keep-wav` | off | Also keep each chunk as `000001.wav`, `000002.wav`, … alongside the MP3 |
| `--verbose` | off | Show the third-party library noise hidden by default (TensorFlow/CUDA logs, torch and matplotlib warnings) |
| `--debug` | off | Script's own timestamped timing and splitting detail, plus a per-step timing breakdown |

`--verbose` and `--debug` are independent and can be combined.

## Output

```
INPUT_audio_YYYYMMDD_HHMMSS/
├── INPUT.mp3          # the whole book
└── 000001.wav …       # only with --keep-wav
```

- Mono, 24 kHz, MP3 variable bitrate.
- Quality is `MP3_COMPRESSION_LEVEL = 0.3` in the script. In VBR mode libsndfile passes `level × 10` to LAME as its VBR quality, so 0.3 is LAME `-V3`. LAME's scale runs from 0 (best, largest) to 9 (smallest). On my 972-word sample this averaged about 65 kbps.
- To change quality, edit `MP3_COMPRESSION_LEVEL` near the top of the script.
- The folder is only created after the text check passes, so a failed check leaves nothing behind. If a run dies partway, the folder holds a partial MP3.

## Pipeline in detail

1. Parse args before any heavy imports, so `--help`, a missing file or a bad option fails instantly.
2. Quiet third-party noise unless `--verbose`: sets `TF_CPP_MIN_LOG_LEVEL=3` and `USE_TF=0` (Kokoro is PyTorch-only; `USE_TF=0` tells `transformers` not to import TensorFlow) and filters a matplotlib warning and two torch warnings. Both env vars use `setdefault`, so you can override them from the shell.
3. Fetch the NLTK `punkt_tab` data if needed (`nltk.download("punkt_tab", quiet=True)`), then load Kokoro (`KPipeline(lang_code="a", ...)`, American English).
4. `" ".join(text.split())` collapses all whitespace, then a newline is inserted after sentence-ending closing quotes (`.?!` followed by `”`) so dialogue splits cleanly. Only the curly `”` gets this; straight `"` quotes don't.
5. Sentence split with `nltk.sent_tokenize`.
6. Count phonemes per sentence via `pipeline.g2p()`.
7. Pack sentences greedily into chunks up to `--max-phonemes`.
8. Oversize sentences get broken up in `_iter_parts`:
   - `_find_best_split` tries each delimiter in `: ; ,` order, picks the occurrence closest to the middle, and accepts the first split where both halves fit.
   - Failing that, `_split_recursively` splits at every `:`, then at every `;` in any piece still too long, then every `,`, then finally at the space nearest the middle (looking left first), recursing until the pieces fit. Step 7's packer then regroups the small pieces.
   - If a piece still doesn't fit (no spaces at all), it's emitted alone with a visible warning on stderr: chunk number, phoneme count and the first 70 characters.
9. The lower-cased, whitespace-stripped original text must equal the concatenated chunks, or the script aborts before generating any audio.
10. Warm up the model with a short phrase, then generate each chunk, appending to a single open `soundfile.SoundFile` MP3. WAVs, if requested, are written to a `.wav.tmp` file and atomically renamed. A chunk that raises an error is reported and skipped; a chunk where the model returns no audio is skipped with no message at all.
11. The closing summary shows word count, estimated reading time (at `--wpm`), actual audio duration, total processing time.

## The 510-phoneme limit

Kokoro's per-piece limit is 510 phonemes. For English, Kokoro's own pipeline re-splits long input (preferring sentence ends, then `:`/`;`, then commas). The script splits first so it can choose more logical break points and verify the result. Truncation (`ps = ps[:510]`) only happens when Kokoro's splitter can't find a break, which is when the warning in step 8 appears.

Sentences are counted individually but joined with a space, and each join adds a phoneme I don't count. The 30-phoneme gap between the default 480 and the 510 limit absorbs up to 30 joins, and beyond that Kokoro re-splits at punctuation.

Kokoro's documentation is its [GitHub README](https://github.com/hexgrad/kokoro) and [model card](https://huggingface.co/hexgrad/Kokoro-82M). The splitting and truncation described here are in [`kokoro/pipeline.py`](https://github.com/hexgrad/kokoro/blob/main/kokoro/pipeline.py).

## Performance reference

Measured on my machine with a 972-word sample (about 5:01 of audio, 14 chunks):

| Phase | Time |
|---|---|
| Kokoro load | ~2 s |
| Text split + verify | ~0.5 s |
| Speech generation | ~13 to 15 s (about 0.7 to 1.1 s per chunk) |
| Total | ~17 s |

Use `--debug` for a per-step breakdown on your own hardware.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Long pause after "Loading libraries and models…" | That's torch loading. On the first run there's another long pause after "Initializing TTS pipeline..." while the model loads (and downloads) |
| Wall of TensorFlow/CUDA/matplotlib text | Only with `--verbose`, or if you've set `TF_CPP_MIN_LOG_LEVEL` yourself |
| `usage: …` error instantly | Missing input file, file not found, or `--max-phonemes` outside 1 to 510 |
| `WARNING: chunk N could not be split below …` | A long stretch of text with no spaces, like a long URL, and Kokoro may cut it short. Add spaces to it in the input (or delete it) and re-run |
| `Error processing chunk N: …` | That chunk is skipped, so its text is missing from the MP3 and the audio jumps straight to the next chunk. Re-run. There's no option to print a chunk's text, so the error message is the main clue |
| `Verification failed … Aborting` | The chunker lost or changed text. This shouldn't happen — re-run with `--debug` and look for the `OVERSIZED_SENTENCE` lines |
