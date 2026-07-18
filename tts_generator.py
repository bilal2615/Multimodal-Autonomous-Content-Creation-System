import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from openrouter_utils import (
    OPENROUTER_SPEECH_URL,
    OpenRouterAPIError,
    get_openrouter_paid_key,
    post_binary,
    write_json_file,
)


PAID_KEY_LABEL = "openRouter_PAID"
DEFAULT_MODEL = "hexgrad/kokoro-82m"
DEFAULT_VOICE = "af_bella"
DEFAULT_RESPONSE_FORMAT = "mp3"
DEFAULT_MIN_WORDS = 55
DEFAULT_MAX_WORDS = 75


def get_ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def build_tts_manifest(
    *,
    status: str,
    text: str,
    model: str,
    voice: str,
    out_path: Path,
    response_format: str,
    speed: float,
    error_message: str | None = None,
    chunk_count: int | None = None,
    chunk_files: list[str] | None = None,
) -> dict[str, Any]:
    manifest = {
        "status": status,
        "model": model,
        "voice": voice,
        "response_format": response_format,
        "speed": speed,
        "text": text,
        "output_path": str(out_path),
    }
    if error_message:
        manifest["error"] = error_message
    if chunk_count is not None:
        manifest["chunk_count"] = chunk_count
    if chunk_files is not None:
        manifest["chunk_files"] = chunk_files
    return manifest


def write_text_only_manifest(
    text: str,
    out_path: Path,
    model: str,
    voice: str,
    response_format: str,
    speed: float,
    error_message: str,
    chunk_count: int | None = None,
) -> dict[str, Any]:
    manifest = build_tts_manifest(
        status="text_only",
        text=text,
        model=model,
        voice=voice,
        out_path=out_path,
        response_format=response_format,
        speed=speed,
        error_message=error_message,
        chunk_count=chunk_count,
    )
    manifest_path = out_path.parent / f"{out_path.stem}.tts_request.json"
    write_json_file(manifest_path, manifest)
    return manifest


def split_into_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def chunk_text(text: str, min_words: int = DEFAULT_MIN_WORDS, max_words: int = DEFAULT_MAX_WORDS) -> list[str]:
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = count_words(sentence)
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current).strip())
            current = [sentence]
            current_words = sentence_words
            continue

        current.append(sentence)
        current_words += sentence_words

        if current_words >= min_words:
            chunks.append(" ".join(current).strip())
            current = []
            current_words = 0

    if current:
        if chunks and count_words(current[0]) < min_words:
            chunks[-1] = f"{chunks[-1]} {' '.join(current).strip()}".strip()
        else:
            chunks.append(" ".join(current).strip())

    return chunks


def normalize_output_path(out_path: Path, response_format: str) -> Path:
    if out_path.suffix:
        return out_path
    return out_path.with_suffix(f".{response_format}")


def build_chunk_path(base_path: Path, chunk_index: int) -> Path:
    return base_path.parent / f"{base_path.stem}_part_{chunk_index:02d}{base_path.suffix}"


def generate_speech_chunk(
    text: str,
    out_path: Path,
    model: str,
    voice: str,
    response_format: str,
    speed: float,
) -> dict[str, Any]:
    api_key = get_openrouter_paid_key()
    out_path = normalize_output_path(out_path, response_format)

    body = {
        "model": model,
        "input": text,
        "voice": voice,
        "response_format": response_format,
        "speed": speed,
    }

    try:
        audio_bytes = post_binary(
            OPENROUTER_SPEECH_URL,
            body,
            api_key,
            key_label=PAID_KEY_LABEL,
            timeout=180,
        )
    except OpenRouterAPIError as exc:
        if exc.status_code in {402, 429}:
            return write_text_only_manifest(
                text=text,
                out_path=out_path,
                model=model,
                voice=voice,
                response_format=response_format,
                speed=speed,
                error_message=str(exc),
            )
        raise

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio_bytes)

    manifest = build_tts_manifest(
        status="generated",
        text=text,
        model=model,
        voice=voice,
        out_path=out_path,
        response_format=response_format,
        speed=speed,
        chunk_count=1,
    )
    manifest_path = out_path.parent / f"{out_path.stem}.tts_request.json"
    write_json_file(manifest_path, manifest)
    return manifest


def combine_audio_chunks(chunk_paths: list[Path], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(chunk_paths) == 1:
        out_path.write_bytes(chunk_paths[0].read_bytes())
        return

    try:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
            concat_file = Path(handle.name)
            for chunk_path in chunk_paths:
                handle.write(f"file '{chunk_path.resolve().as_posix()}'\n")

        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(out_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        concat_file.unlink(missing_ok=True)
        return
    except Exception:
        if "concat_file" in locals():
            concat_file.unlink(missing_ok=True)

    with out_path.open("wb") as combined:
        for chunk_path in chunk_paths:
            combined.write(chunk_path.read_bytes())


def generate_speech(
    text: str,
    out_path: Path,
    model: str = DEFAULT_MODEL,
    voice: str = DEFAULT_VOICE,
    response_format: str = DEFAULT_RESPONSE_FORMAT,
    speed: float = 1.0,
) -> dict[str, Any]:
    out_path = normalize_output_path(out_path, response_format)
    chunks = chunk_text(text)
    if not chunks:
        raise RuntimeError("No text available for TTS generation.")

    chunk_manifests: list[dict[str, Any]] = []
    chunk_paths: list[Path] = []

    for index, chunk_text_value in enumerate(chunks, start=1):
        chunk_path = build_chunk_path(out_path, index)
        manifest = generate_speech_chunk(
            text=chunk_text_value,
            out_path=chunk_path,
            model=model,
            voice=voice,
            response_format=response_format,
            speed=speed,
        )
        chunk_manifests.append(manifest)
        if manifest["status"] != "generated":
            return write_text_only_manifest(
                text=text,
                out_path=out_path,
                model=model,
                voice=voice,
                response_format=response_format,
                speed=speed,
                error_message=manifest.get("error", "Chunk generation failed."),
                chunk_count=len(chunks),
            )
        chunk_paths.append(chunk_path)

    combine_audio_chunks(chunk_paths, out_path)

    manifest = build_tts_manifest(
        status="generated",
        text=text,
        model=model,
        voice=voice,
        out_path=out_path,
        response_format=response_format,
        speed=speed,
        chunk_count=len(chunks),
        chunk_files=[str(path) for path in chunk_paths],
    )
    manifest_path = out_path.parent / f"{out_path.stem}.tts_request.json"
    write_json_file(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate speech audio via OpenRouter.")
    parser.add_argument("--text", required=True, help="Narration text to synthesize.")
    parser.add_argument("--out", required=True, help="Path to save the audio output.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenRouter TTS model slug. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help=f"Voice name to use. Default: {DEFAULT_VOICE}",
    )
    parser.add_argument(
        "--format",
        default=DEFAULT_RESPONSE_FORMAT,
        choices=["mp3", "wav", "pcm"],
        help=f"Audio output format. Default: {DEFAULT_RESPONSE_FORMAT}",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier. Default: 1.0",
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print the chunked narration text and exit without generating audio.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.show_chunks:
        preview = {
            "chunks": chunk_text(args.text),
        }
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        return

    manifest = generate_speech(
        text=args.text,
        out_path=Path(args.out),
        model=args.model,
        voice=args.voice,
        response_format=args.format,
        speed=args.speed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
