"""
A script to convert a large text file into multiple speech audio files
by splitting the text into chunks and processing them sequentially.
"""

from __future__ import annotations

import argparse
import codecs
import os
import re
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# --- Constants ---
DEFAULT_VOICE = "af_sky"
KOKORO_REPO_ID = "hexgrad/Kokoro-82M"
# Kokoro's hard per-piece limit; anything longer is truncated (audio silently lost).
KOKORO_PHONEME_LIMIT = 510
# Target a phoneme count safely below the model's limit.
MAX_PHONEME_LENGTH = 480
AUDIO_SAMPLE_RATE = 24000
# Average aloud reading speed in words per minute for estimation
WORDS_PER_MINUTE = 160
# MP3 settings. In VBR mode libsndfile passes compression_level * 10 to LAME as its VBR quality
# (LAME's "-V" scale: 0 = best/largest ... 9 = smallest). 0.3 -> -V3. The commonly recommended
# setting for mono spoken-word audio is -V6 (0.6); this is deliberately higher quality.
# (Source: libsndfile src/mpeg_l3_encode.c)
MP3_BITRATE_MODE = "VARIABLE"
MP3_COMPRESSION_LEVEL = 0.3
# Preferred split points for over-long sentences, strongest first.
SPLIT_DELIMITERS = (":", ";", ",")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reads a text file, splits it into phoneme-based chunks, and converts each to speech.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_file", type=Path, help="The text file to be processed.")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="The voice to use for text-to-speech.")
    parser.add_argument("--max-phonemes", type=int, default=MAX_PHONEME_LENGTH,
                        help="The maximum phoneme length of each text chunk.")
    parser.add_argument("--wpm", type=int, default=WORDS_PER_MINUTE,
                        help="Words per minute for reading time estimation.")
    parser.add_argument("--keep-wav", action="store_true",
                        help="Also keep each chunk as its own numbered .wav file (default: MP3 only).")
    parser.add_argument("--verbose", action="store_true",
                        help="Show third-party library warnings and logs (TensorFlow, torch, matplotlib) "
                             "that are hidden by default.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode with detailed timing information.")
    args = parser.parse_args()
    if not 1 <= args.max_phonemes <= KOKORO_PHONEME_LIMIT:
        parser.error(f"--max-phonemes must be between 1 and {KOKORO_PHONEME_LIMIT} (Kokoro's hard limit)")
    if not args.input_file.is_file():
        parser.error(f"input file not found: {args.input_file}")
    return args


# Parse arguments BEFORE the slow imports below, so --help, a missing input file or a bad option
# fail instantly instead of after several seconds of loading torch.
ARGS = parse_args()

# Quiet noisy third-party start-up output unless --verbose is given. This must happen BEFORE the heavy
# imports below. setdefault lets the shell override these too.
if not ARGS.verbose:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # silence TensorFlow/CUDA C++ log lines
    os.environ.setdefault("USE_TF", "0")  # Kokoro is PyTorch-only; stop transformers importing TensorFlow too
    warnings.filterwarnings("ignore", message="Unable to import Axes3D")  # matplotlib duplicate-install warning

# The imports below pull in torch and take several seconds, so say so before starting them.
_import_start = time.perf_counter()
print("Loading libraries and models (torch, kokoro, nltk)... this can take a few seconds.", flush=True)

import nltk  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from kokoro import KPipeline  # noqa: E402
from tqdm import tqdm  # noqa: E402

print(f"Libraries loaded in {time.perf_counter() - _import_start:.1f}s.", flush=True)

# --- Suppress specific library warnings (unless --verbose) ---
if not ARGS.verbose:
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.rnn")
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch.nn.utils.weight_norm")


def debug_print(message: str, debug: bool = False) -> None:
    """Print debug message with timestamp if debug mode is enabled."""
    if debug:
        print(f"[DEBUG {datetime.now():%H:%M:%S.%f}"[:-3] + f"] {message}")


@contextmanager
def timed(label: str, timings: dict[str, float], debug: bool = False) -> Iterator[None]:
    """Record the wall time of the enclosed block in `timings[label]` and log it in debug mode."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[label] = time.perf_counter() - start
        debug_print(f"{label} completed in {timings[label]:.3f}s", debug)


def count_phonemes(pipeline: KPipeline, text: str) -> int:
    """Number of phonemes the pipeline's G2P produces for `text`."""
    phonemes, _ = pipeline.g2p(text)
    return len(phonemes)


def read_text_file(path: Path) -> str:
    """
    Reads a text file saved as UTF-8 (with or without BOM), UTF-16 (with BOM) or, failing those, Windows-1252.
    """
    data = path.read_bytes()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        print(f"'{path.name}' is not UTF-8; reading it as Windows-1252.")
        return data.decode("cp1252")


def generate_audio(
    pipeline: KPipeline, text: str, voice: str, speed: float = 1.0, debug: bool = False
) -> np.ndarray | None:
    """Generates TTS audio samples for a text chunk, or None if the model produced nothing."""
    debug_print(f"Starting TTS generation for chunk (length: {len(text)})", debug)
    start = time.perf_counter()

    audio_parts = [
        audio
        for _, _, audio in pipeline(text, voice=voice, speed=speed, split_pattern=None)
        if audio is not None and audio.numel() > 0
    ]
    debug_print(f"Audio generation completed in {time.perf_counter() - start:.3f}s ({len(audio_parts)} parts)", debug)

    return np.concatenate(audio_parts) if audio_parts else None


def write_wav(path: Path, audio: np.ndarray) -> None:
    """Writes `audio` to `path` via a sibling temp file, so a crash never leaves a half-written .wav behind."""
    tmp_path = path.with_suffix(".wav.tmp")
    sf.write(tmp_path, audio, AUDIO_SAMPLE_RATE, format="WAV")
    tmp_path.replace(path)


def _find_best_split(text: str, pipeline: KPipeline, max_phonemes: int) -> list[str] | None:
    """
    Tries to find the best single split point (closest to the middle) in a text that is too long.
    """
    center = len(text) // 2
    for delimiter in SPLIT_DELIMITERS:
        indices = sorted(
            (m.start() for m in re.finditer(re.escape(delimiter), text)),
            key=lambda i: abs(i - center),
        )
        for idx in indices:
            parts = [text[: idx + 1].strip(), text[idx + 1:].strip()]
            if all(parts) and all(count_phonemes(pipeline, p) <= max_phonemes for p in parts):
                return parts
    return None


def _split_recursively(
    text: str, pipeline: KPipeline, max_phonemes: int, debug: bool, delimiters: tuple[str, ...]
) -> list[str]:
    """
    Fallback method to recursively split a text string by a sequence of delimiters,
    with a final fallback to splitting by space near the middle.
    """
    if count_phonemes(pipeline, text) <= max_phonemes:
        return [text]

    if not delimiters:
        # Final fallback: split at a space near the middle (searching left first, then right)
        center = len(text) // 2
        split_idx = text.rfind(" ", 0, center)
        if split_idx == -1:
            split_idx = text.find(" ", center)

        if split_idx == -1:
            debug_print(f"Warning: Could not split phrase further: '{text[:70]}...'", debug)
            return [text]

        debug_print("Warning: No delimiters found. Splitting at space near middle.", debug)
        halves = (text[:split_idx].strip(), text[split_idx:].strip())
        return [
            piece
            for half in halves
            if half
            for piece in _split_recursively(half, pipeline, max_phonemes, debug, ())
        ]

    current, *remaining = delimiters
    remaining = tuple(remaining)
    parts = re.split(f"(?<={re.escape(current)})", text)

    if len(parts) <= 1:
        return _split_recursively(text, pipeline, max_phonemes, debug, remaining)

    return [
        piece
        for part in map(str.strip, parts)
        if part
        for piece in _split_recursively(part, pipeline, max_phonemes, debug, remaining)
    ]


def _normalise_text(text: str) -> str:
    """Collapse all whitespace (including newlines) to single spaces."""
    return " ".join(text.split())


def _iter_parts(text: str, pipeline: KPipeline, max_phonemes: int, debug: bool) -> Iterator[tuple[str, int]]:
    """Yields (text, phoneme_count) for every sentence, or sub-sentence piece if a sentence is too long."""
    text = re.sub(r"([.?!])”\s*", r"\1”\n", _normalise_text(text))

    for paragraph in text.splitlines():
        for sentence in map(str.strip, nltk.sent_tokenize(paragraph.strip())):
            if not sentence:
                continue

            sentence_count = count_phonemes(pipeline, sentence)
            if sentence_count <= max_phonemes:
                yield sentence, sentence_count
                continue

            debug_print(f"Info: Sentence exceeds limit ({sentence_count}/{max_phonemes}).", debug)
            debug_print(f"==> OVERSIZED_SENTENCE: {sentence}", debug)

            pieces = _find_best_split(sentence, pipeline, max_phonemes)
            if pieces:
                debug_print("Found an ideal single split point.", debug)
            else:
                debug_print("Could not find a single ideal split. Splitting hierarchically.", debug)
                pieces = _split_recursively(sentence, pipeline, max_phonemes, debug, SPLIT_DELIMITERS)
            debug_print(f"==> SPLIT RESULT: {' ✂️ '.join(pieces)}", debug)

            for piece in pieces:
                yield piece, count_phonemes(pipeline, piece)


def split_text_by_phonemes(text: str, pipeline: KPipeline, max_phonemes: int, debug: bool = False) -> list[str]:
    """
    Splits text into chunks with a phoneme count less than `max_phonemes`.
    """
    debug_print(f"Starting phoneme-based text splitting (target: < {max_phonemes} phonemes)", debug)

    chunks: list[str] = []
    current: list[str] = []
    current_count = 0

    def flush() -> None:
        nonlocal current, current_count
        if current:
            chunks.append(" ".join(current))
        current, current_count = [], 0

    for part, count in _iter_parts(text, pipeline, max_phonemes, debug):
        if count > max_phonemes:
            # Unsplittable oversized piece: emit on its own rather than merging it.
            print(
                f"WARNING: chunk {len(chunks) + (1 if current else 0) + 1} could not be split below "
                f"{max_phonemes} phonemes (got {count}); Kokoro may truncate it: {part[:70]!r}...",
                file=sys.stderr,
            )
            flush()
            chunks.append(part)
            continue

        if current_count + count > max_phonemes:
            flush()
        current.append(part)
        current_count += count

    flush()
    debug_print(f"Text splitting produced {len(chunks)} chunks", debug)
    return chunks


def create_output_folder(input_file: Path) -> Path:
    """Creates a uniquely named folder for the output audio files."""
    folder = Path(f"{input_file.stem}_audio_{datetime.now():%Y%m%d_%H%M%S}")
    folder.mkdir(exist_ok=True)
    return folder


def verify_chunks(original_text: str, chunks: list[str], debug: bool = False) -> bool:
    """
    Performs a simple verification to ensure no content was lost during chunking
    (compares the texts ignoring all whitespace and case).
    """
    def squash(s: str) -> str:
        return "".join(s.split()).lower()

    result = squash(original_text) == squash("".join(chunks))
    if not result:
        debug_print("Verification failed: Normalized strings do not match.", debug)
    return result


def process_chunks_sequentially(
    pipeline: KPipeline, chunks: list[str], output_folder: Path, mp3_path: Path, voice: str,
    keep_wav: bool = False, debug: bool = False,
) -> float:
    """
    Generates audio for each chunk in order, appending it to a single MP3 (and optionally
    saving a per-chunk WAV). Returns the total audio duration in seconds.
    """
    start = time.perf_counter()
    try:
        list(pipeline("Hello world, this is a test.", voice=voice, speed=1.0, split_pattern=None))
        debug_print(f"Pipeline warmed up successfully in {time.perf_counter() - start:.3f}s", debug)
        print("Pipeline warmed up successfully.")
    except Exception as e:
        debug_print(f"Pipeline warmup failed in {time.perf_counter() - start:.3f}s: {e}", debug)
        print(f"Warning: Pipeline warmup failed: {e}")

    total_samples = 0
    with sf.SoundFile(mp3_path, "w", samplerate=AUDIO_SAMPLE_RATE, channels=1,
                      format="MP3", subtype="MPEG_LAYER_III",
                      bitrate_mode=MP3_BITRATE_MODE, compression_level=MP3_COMPRESSION_LEVEL) as mp3:
        for i, chunk in enumerate(tqdm(chunks, desc="Generating Audio", mininterval=0.5), start=1):
            try:
                audio = generate_audio(pipeline, chunk, voice, debug=debug)
                if audio is None:
                    continue
                mp3.write(audio)
                total_samples += len(audio)
                if keep_wav:
                    write_wav(output_folder / f"{i:06d}.wav", audio)
            except Exception as e:
                tqdm.write(f"Error processing chunk {i}: {e}")

    return total_samples / AUDIO_SAMPLE_RATE


def format_seconds_to_hms(seconds: float) -> str:
    """Formats a duration in seconds into HH:MM:SS format."""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def main(args: argparse.Namespace) -> int:
    """Main function to orchestrate the text-to-speech processing."""
    nltk.download("punkt_tab", quiet=True)  # what sent_tokenize actually loads
    debug = args.debug

    timings: dict[str, float] = {}
    overall_start = time.perf_counter()
    debug_print("=== STARTING TEXT-TO-SPEECH PROCESSING ===", debug)

    print("Initializing TTS pipeline...")
    with timed("Step 1 (Pipeline Init)", timings, debug):
        pipeline = KPipeline(lang_code="a", repo_id=KOKORO_REPO_ID)

    print(f"Reading '{args.input_file.name}' and splitting into chunks of < {args.max_phonemes} phonemes...")
    try:
        with timed("Step 2 (Read/Split)", timings, debug):
            original_text = read_text_file(args.input_file)
            chunks = split_text_by_phonemes(original_text, pipeline, args.max_phonemes, debug)
    except Exception as e:
        print(f"Error reading or splitting file: {e}")
        return 1
    if not chunks:
        print(f"Error: '{args.input_file.name}' contains no text.")
        return 1
    print(f"Successfully split text into {len(chunks)} chunks.")

    print("\nVerifying that no content was lost during chunking...")
    with timed("Step 3 (Verify)", timings, debug):
        verified = verify_chunks(original_text, chunks, debug)
    if not verified:
        print("Error: Verification failed. The chunked text does not match the original. Aborting.")
        return 1
    print("Verification successful: Chunked text appears to match original.")

    with timed("Step 4 (Create folder)", timings, debug):
        output_folder = create_output_folder(args.input_file)
    mp3_path = output_folder / f"{args.input_file.stem}.mp3"
    print(f"\nCreated output folder: {output_folder}")

    print(f"\nProcessing {len(chunks)} chunks...")
    with timed("Step 5 (TTS Process)", timings, debug):
        total_audio_seconds = process_chunks_sequentially(
            pipeline, chunks, output_folder, mp3_path, args.voice, keep_wav=args.keep_wav, debug=debug
        )

    print(f"\nProcessing complete. Output: {mp3_path}")

    overall_time = time.perf_counter() - overall_start
    word_count = len(original_text.split())

    print("\n--- FINAL SUMMARY ---")
    print(f"Total Words: {word_count}")
    print(f"Estimated Reading Time ({args.wpm} WPM): {format_seconds_to_hms(word_count / args.wpm * 60)}")
    print(f"Actual Audio Duration:            {format_seconds_to_hms(total_audio_seconds)}")
    print(f"Total Processing Time:            {format_seconds_to_hms(overall_time)}")

    if debug and overall_time > 0:
        debug_print("=== TIMING BREAKDOWN ===", debug)
        for label, seconds in timings.items():
            debug_print(f"{label + ':':<26}{seconds:.3f}s ({seconds / overall_time:.1%})", debug)
        if chunks:
            debug_print(f"  - Average per chunk:  {timings['Step 5 (TTS Process)'] / len(chunks):.3f}s", debug)

    return 0


if __name__ == "__main__":
    sys.exit(main(ARGS))
