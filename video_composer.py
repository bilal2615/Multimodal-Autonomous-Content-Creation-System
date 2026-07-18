import argparse
import json
import re
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from openrouter_utils import write_json_file
from story_utils import iter_story_visual_units
from tts_generator import DEFAULT_MODEL as DEFAULT_TTS_MODEL
from tts_generator import DEFAULT_VOICE as DEFAULT_TTS_VOICE
from tts_generator import combine_audio_chunks
from tts_generator import generate_speech


DEFAULT_FRAME_SIZE = "1280:720"
DEFAULT_FPS = 24
DEFAULT_FONT = Path(r"C:\Windows\Fonts\georgia.ttf")
DEFAULT_SUBTITLE_WIDTH = 34
DEFAULT_SUBTITLE_STYLE = "scroll_full"
LOWER_BAND_HEIGHT_RATIO = 0.40
LOWER_BAND_Y_RATIO = 0.60
LOWER_BAND_BOX_OPACITY = 0.16
LOWER_BAND_LINE_SPACING = 2
LOWER_BAND_FONT_SIZE = 24
LOWER_BAND_SUBTITLE_WIDTH = 44
WORD_GROUP_MIN_SENTENCES = 2
WORD_GROUP_MAX_SENTENCES = 3
WORD_GROUP_WRAP_WIDTH = 22
WORD_GROUP_ASS_FONT_SIZE = 28
WORD_GROUP_ASS_MARGIN_V = 58
WORD_GROUP_ASS_MARGIN_H = 60
WORD_GROUP_BOX_OPACITY = 0.16
WORD_GROUP_BOX_HEIGHT = 96


def get_ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_story(story_path: Path) -> dict[str, Any]:
    return json.loads(story_path.read_text(encoding="utf-8"))


def slugify(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")


def find_visual_unit_image(images_dir: Path, chapter_number: int, section_number: int) -> Path:
    matches = sorted(images_dir.glob(f"chapter_{chapter_number:02d}_section_{section_number:02d}_*.png"))
    if not matches:
        matches = sorted(images_dir.glob(f"chapter_{chapter_number:02d}_*.png"))
    if not matches:
        raise RuntimeError(f"Missing image for chapter {chapter_number} section {section_number} in {images_dir}")
    return matches[0]


def ensure_visual_unit_audio(
    unit: dict[str, Any],
    audio_dir: Path,
    voice: str,
    model: str,
) -> dict[str, Any]:
    chapter_number = int(unit["chapter_number"])
    section_number = int(unit["section_number"])
    output_path = audio_dir / f"chapter_{chapter_number:02d}_section_{section_number:02d}.mp3"
    manifest_path = audio_dir / f"chapter_{chapter_number:02d}_section_{section_number:02d}.tts_request.json"

    if output_path.exists() and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    return generate_speech(
        text=unit["narration_text"],
        out_path=output_path,
        model=model,
        voice=voice,
        response_format="mp3",
        speed=1.0,
    )


def run_ffmpeg(command: list[str]) -> None:
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def get_media_duration_seconds(media_path: Path) -> float:
    ffmpeg = get_ffmpeg_exe()
    result = subprocess.run(
        [ffmpeg, "-i", str(media_path)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    stderr = result.stderr or ""
    marker = "Duration: "
    start = stderr.find(marker)
    if start == -1:
        raise RuntimeError(f"Could not determine duration for {media_path}")
    value = stderr[start + len(marker):].split(",", 1)[0].strip()
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def wrap_subtitle_text(text: str, width: int = DEFAULT_SUBTITLE_WIDTH) -> str:
    collapsed = " ".join(text.split())
    return textwrap.fill(collapsed, width=width, break_long_words=False, break_on_hyphens=False)


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def split_into_sentences(text: str) -> list[str]:
    collapsed = " ".join(text.split()).strip()
    if not collapsed:
        return []
    sentences: list[str] = []
    start = 0
    index = 0
    while index < len(collapsed):
        if collapsed[index] == ".":
            end = index + 1
            while end < len(collapsed) and collapsed[end] in "\"'":
                end += 1
            sentence = collapsed[start:end].strip()
            if sentence:
                sentences.append(sentence)
            while end < len(collapsed) and collapsed[end].isspace():
                end += 1
            start = end
            index = end
            continue
        index += 1
    if start < len(collapsed):
        tail = collapsed[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences


def build_word_groups(
    text: str,
    min_sentences: int = WORD_GROUP_MIN_SENTENCES,
    max_sentences: int = WORD_GROUP_MAX_SENTENCES,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    sentences = split_into_sentences(text)
    if not sentences:
        return groups

    group_index = 1
    cursor = 0
    while cursor < len(sentences):
        remaining = len(sentences) - cursor
        if remaining <= max_sentences:
            take = remaining
        elif remaining % min_sentences == 1:
            take = max_sentences
        else:
            take = min_sentences
        chunk_sentences = sentences[cursor:cursor + take]
        chunk_text = " ".join(chunk_sentences).strip()
        groups.append(
            {
                "group_index": group_index,
                "text": chunk_text,
                "word_count": count_words(chunk_text),
                "sentence_count": len(chunk_sentences),
            }
        )
        cursor += take
        group_index += 1
    return groups


def build_visual_unit_caption_file(
    unit: dict[str, Any],
    captions_dir: Path,
    subtitle_style: str = DEFAULT_SUBTITLE_STYLE,
) -> Path:
    chapter_number = int(unit["chapter_number"])
    section_number = int(unit["section_number"])
    captions_dir.mkdir(parents=True, exist_ok=True)
    caption_path = captions_dir / f"chapter_{chapter_number:02d}_section_{section_number:02d}.txt"
    wrap_width = LOWER_BAND_SUBTITLE_WIDTH if subtitle_style == "lower_band" else DEFAULT_SUBTITLE_WIDTH
    caption_path.write_text(wrap_subtitle_text(unit["narration_text"], width=wrap_width), encoding="utf-8")
    return caption_path


def format_ass_timestamp(seconds: float) -> str:
    total_centiseconds = max(0, int(round(seconds * 100)))
    hours = total_centiseconds // 360000
    remainder = total_centiseconds % 360000
    minutes = remainder // 6000
    remainder %= 6000
    whole_seconds = remainder // 100
    centiseconds = remainder % 100
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{centiseconds:02d}"


def escape_ass_text(text: str) -> str:
    return text.replace("{", r"\{").replace("}", r"\}")


def build_word_group_ass_file(
    subtitle_entries: list[dict[str, Any]],
    ass_path: Path,
    *,
    frame_size: str = DEFAULT_FRAME_SIZE,
) -> Path:
    width, height = frame_size.split(":")
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColor, SecondaryColor, OutlineColor, BackColor, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            "Style: WordGroup,"
            "Georgia,"
            f"{WORD_GROUP_ASS_FONT_SIZE},"
            "&H00FFFFFF,&H00FFFFFF,&H00000000,"
            "&HFF000000,"
            "0,0,0,0,100,100,0,0,1,2,0,2,"
            f"{WORD_GROUP_ASS_MARGIN_H},{WORD_GROUP_ASS_MARGIN_H},{WORD_GROUP_ASS_MARGIN_V},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for entry in subtitle_entries:
        lines.append(
            "Dialogue: 0,"
            f"{format_ass_timestamp(float(entry['start']))},"
            f"{format_ass_timestamp(float(entry['end']))},"
            "WordGroup,,0,0,0,,"
            f"{escape_ass_text(str(entry.get('display_text', entry['text'])))}"
        )
    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ass_path


def ffmpeg_escape_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", "\\:")


def ffmpeg_filter_file_path(path: Path) -> str:
    if not path.is_absolute():
        return path.as_posix()
    try:
        relative_path = path.resolve().relative_to(Path.cwd().resolve())
        return relative_path.as_posix()
    except ValueError:
        return path.resolve().as_posix().replace(":", "\\\\:")


def build_video_filter(
    width: str,
    height: str,
    *,
    caption_file: Path | None,
    audio_duration: float,
    subtitle_style: str = DEFAULT_SUBTITLE_STYLE,
) -> str:
    base = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    if caption_file is None:
        return f"{base},format=yuv420p"

    fontfile = ffmpeg_escape_path(DEFAULT_FONT)
    textfile = ffmpeg_escape_path(caption_file)
    if subtitle_style == "lower_band":
        raise RuntimeError("The lower_band subtitle style requires filter_complex, not build_video_filter().")

    scroll_expr = f"h*0.80-((h*0.48+text_h)*t/{audio_duration:.3f})"
    drawtext = (
        "drawtext="
        f"fontfile='{fontfile}':"
        f"textfile='{textfile}':"
        "reload=0:"
        "fontcolor=white:"
        "fontsize=38:"
        "line_spacing=8:"
        "borderw=3:"
        "bordercolor=black@0.75:"
        "shadowx=2:"
        "shadowy=2:"
        "shadowcolor=black@0.55:"
        "box=1:"
        "boxcolor=black@0.22:"
        "boxborderw=18:"
        "x=(w-text_w)/2:"
        f"y={scroll_expr}"
    )
    return f"{base},{drawtext},format=yuv420p"


def build_lower_band_filter_complex(
    width: str,
    height: str,
    *,
    caption_file: Path,
    audio_duration: float,
) -> str:
    fontfile = ffmpeg_escape_path(DEFAULT_FONT)
    textfile = ffmpeg_escape_path(caption_file)
    band_y = int(int(height) * LOWER_BAND_Y_RATIO)
    band_h = max(1, int(int(height) * LOWER_BAND_HEIGHT_RATIO))
    scroll_expr = f"{band_y + band_h}-(({band_h}+text_h)*t/{audio_duration:.3f})"
    return (
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2[bg];"
        f"[bg]drawbox=x=0:y={band_y}:w=iw:h={band_h}:color=black@{LOWER_BAND_BOX_OPACITY}:t=fill[bgbox];"
        f"color=c=black@0.0:s={width}x{height}:d={audio_duration:.3f},format=rgba[txtbase];"
        "[txtbase]drawtext="
        f"fontfile='{fontfile}':"
        f"textfile='{textfile}':"
        "reload=0:"
        "fontcolor=white:"
        f"fontsize={LOWER_BAND_FONT_SIZE}:"
        f"line_spacing={LOWER_BAND_LINE_SPACING}:"
        "borderw=2:"
        "bordercolor=black@0.75:"
        "shadowx=2:"
        "shadowy=2:"
        "shadowcolor=black@0.55:"
        "box=0:"
        "x=(w-text_w)/2:"
        f"y={scroll_expr}[txt];"
        f"[txt]crop=w=iw:h={band_h}:x=0:y={band_y}[txtcrop];"
        f"[bgbox][txtcrop]overlay=0:{band_y}:format=auto,format=yuv420p[v]"
    )


def build_word_group_video_filter(
    width: str,
    height: str,
    *,
    ass_file: Path,
) -> str:
    base = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    ass_path = ffmpeg_filter_file_path(ass_file)
    box_y = int(height) - WORD_GROUP_BOX_HEIGHT - 24
    force_style = (
        "FontName=Georgia,"
        f"Fontsize={WORD_GROUP_ASS_FONT_SIZE},"
        "PrimaryColour=&H00FFFFFF,"
        "SecondaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,"
        "BackColour=&HFF000000,"
        "BorderStyle=1,"
        "Outline=2,"
        "Shadow=0,"
        "Bold=0,"
        "Italic=0,"
        "Alignment=2,"
        f"MarginL={WORD_GROUP_ASS_MARGIN_H},"
        f"MarginR={WORD_GROUP_ASS_MARGIN_H},"
        f"MarginV={WORD_GROUP_ASS_MARGIN_V}"
    )
    return (
        f"{base},"
        f"drawbox=x=0:y={box_y}:w=iw:h={WORD_GROUP_BOX_HEIGHT}:color=black@{WORD_GROUP_BOX_OPACITY}:t=fill,"
        f"subtitles='{ass_path}':force_style='{force_style}',"
        "format=yuv420p"
    )


def ensure_word_group_audio(
    unit: dict[str, Any],
    audio_dir: Path,
    subtitles_dir: Path,
    voice: str,
    model: str,
) -> dict[str, Any]:
    chapter_number = int(unit["chapter_number"])
    section_number = int(unit["section_number"])
    prefix = f"chapter_{chapter_number:02d}_section_{section_number:02d}"
    combined_audio_path = audio_dir / f"{prefix}.mp3"
    manifest_path = audio_dir / f"{prefix}.word_groups.json"
    ass_path = subtitles_dir / f"{prefix}.ass"

    if combined_audio_path.exists() and manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        subtitle_entries = existing_manifest.get("subtitle_entries")
        if isinstance(subtitle_entries, list):
            build_word_group_ass_file(subtitle_entries, ass_path)
        if ass_path.exists():
            existing_manifest["ass_path"] = str(ass_path)
            return existing_manifest

    word_groups = build_word_groups(unit["narration_text"])
    if not word_groups:
        raise RuntimeError(f"No word groups could be built for {prefix}.")

    chunk_dir = audio_dir / f"{prefix}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: list[Path] = []
    chunk_results: list[dict[str, Any]] = []

    for group in word_groups:
        chunk_index = int(group["group_index"])
        chunk_path = chunk_dir / f"chunk_{chunk_index:03d}.mp3"
        last_exc: Exception | None = None
        manifest: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                manifest = generate_speech(
                    text=str(group["text"]),
                    out_path=chunk_path,
                    model=model,
                    voice=voice,
                    response_format="mp3",
                    speed=1.0,
                )
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(2 * (attempt + 1))
        if manifest is None:
            raise RuntimeError(
                f"Word-group TTS generation failed for {prefix} chunk {chunk_index} after retries: {last_exc}"
            )
        if manifest.get("status") != "generated":
            raise RuntimeError(
                f"Word-group TTS generation failed for {prefix} chunk {chunk_index}: {manifest.get('error', 'unknown error')}"
            )
        duration = get_media_duration_seconds(chunk_path)
        chunk_paths.append(chunk_path)
        chunk_results.append(
            {
                "chunk_index": chunk_index,
                "text": group["text"],
                "group_indices": [chunk_index - 1],
                "word_count": group["word_count"],
                "duration_seconds": duration,
                "output_path": str(chunk_path),
            }
        )

    combine_audio_chunks(chunk_paths, combined_audio_path)

    subtitle_entries: list[dict[str, Any]] = []
    time_cursor = 0.0
    for chunk_result in chunk_results:
        group_index = int(chunk_result["chunk_index"]) - 1
        group = word_groups[group_index]
        chunk_duration = float(chunk_result["duration_seconds"])
        display_text = wrap_subtitle_text(str(group["text"]), width=WORD_GROUP_WRAP_WIDTH).replace("\n", r"\N")
        subtitle_entries.append(
            {
                "group_index": int(group["group_index"]),
                "text": group["text"],
                "display_text": display_text,
                "start": time_cursor,
                "end": time_cursor + chunk_duration,
                "word_count": int(group["word_count"]),
            }
        )
        time_cursor += chunk_duration

    build_word_group_ass_file(subtitle_entries, ass_path)

    manifest = {
        "status": "generated",
        "model": model,
        "voice": voice,
        "output_path": str(combined_audio_path),
        "ass_path": str(ass_path),
        "audio_chunk_count": len(chunk_results),
        "subtitle_group_count": len(subtitle_entries),
        "audio_chunks": chunk_results,
        "subtitle_entries": subtitle_entries,
    }
    write_json_file(manifest_path, manifest)
    return manifest


def compose_chapter_video(
    image_path: Path,
    audio_path: Path,
    output_path: Path,
    *,
    caption_file: Path | None = None,
    frame_size: str = DEFAULT_FRAME_SIZE,
    fps: int = DEFAULT_FPS,
    subtitle_style: str = DEFAULT_SUBTITLE_STYLE,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = frame_size.split(":")
    ffmpeg = get_ffmpeg_exe()
    audio_duration = get_media_duration_seconds(audio_path)
    command = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
    ]

    if caption_file is not None and subtitle_style == "lower_band":
        filter_complex = build_lower_band_filter_complex(
            width,
            height,
            caption_file=caption_file,
            audio_duration=audio_duration,
        )
        command.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-map",
                "1:a",
            ]
        )
    elif caption_file is not None and subtitle_style == "word_groups":
        video_filter = build_word_group_video_filter(
            width,
            height,
            ass_file=caption_file,
        )
        command.extend(["-vf", video_filter])
    else:
        video_filter = build_video_filter(
            width,
            height,
            caption_file=caption_file,
            audio_duration=audio_duration,
            subtitle_style=subtitle_style,
        )
        command.extend(["-vf", video_filter])

    command.extend(
        [
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-tune",
            "stillimage",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ]
    )
    run_ffmpeg(command)


def concat_videos(video_paths: list[Path], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
        concat_file = Path(handle.name)
        for path in video_paths:
            handle.write(f"file '{path.resolve().as_posix()}'\n")

    try:
        command = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(output_path),
        ]
        run_ffmpeg(command)
    finally:
        concat_file.unlink(missing_ok=True)


def build_story_video(
    story_dir: Path,
    voice: str = DEFAULT_TTS_VOICE,
    tts_model: str = DEFAULT_TTS_MODEL,
    add_subtitles: bool = False,
    subtitle_style: str = DEFAULT_SUBTITLE_STYLE,
) -> dict[str, Any]:
    story_path = story_dir / "story.json"
    images_dir = story_dir / "images"
    if add_subtitles and subtitle_style == "word_groups":
        audio_dir = story_dir / "audio_word_groups"
        captions_dir = story_dir / "subtitles_word_groups"
    else:
        audio_dir = story_dir / "audio"
        captions_dir = story_dir / "captions"
    if add_subtitles and subtitle_style == "lower_band":
        chapters_dir = story_dir / "chapters_subtitled_lower_band"
    elif add_subtitles and subtitle_style == "word_groups":
        chapters_dir = story_dir / "chapters_word_groups"
    else:
        chapters_dir = story_dir / ("chapters_subtitled" if add_subtitles else "chapters")
    final_dir = story_dir / "final"

    payload = load_story(story_path)
    units = iter_story_visual_units(payload)
    chapter_results: list[dict[str, Any]] = []
    chapter_video_paths: list[Path] = []

    for unit in units:
        chapter_number = int(unit["chapter_number"])
        section_number = int(unit["section_number"])
        image_path = find_visual_unit_image(images_dir, chapter_number, section_number)
        if add_subtitles and subtitle_style == "word_groups":
            audio_manifest = ensure_word_group_audio(
                unit=unit,
                audio_dir=audio_dir,
                subtitles_dir=captions_dir,
                voice=voice,
                model=tts_model,
            )
            audio_path = Path(audio_manifest["output_path"])
            caption_path = Path(audio_manifest["ass_path"])
        else:
            audio_manifest = ensure_visual_unit_audio(
                unit=unit,
                audio_dir=audio_dir,
                voice=voice,
                model=tts_model,
            )
            audio_path = Path(audio_manifest["output_path"])
            caption_path = (
                build_visual_unit_caption_file(unit, captions_dir, subtitle_style=subtitle_style)
                if add_subtitles
                else None
            )
        if add_subtitles and subtitle_style == "lower_band":
            suffix = "_subtitled_lower_band"
        elif add_subtitles and subtitle_style == "word_groups":
            suffix = "_word_groups"
        else:
            suffix = "_subtitled" if add_subtitles else ""
        video_path = chapters_dir / f"chapter_{chapter_number:02d}_section_{section_number:02d}{suffix}.mp4"
        compose_chapter_video(
            image_path=image_path,
            audio_path=audio_path,
            output_path=video_path,
            caption_file=caption_path,
            subtitle_style=subtitle_style,
        )
        chapter_video_paths.append(video_path)
        chapter_results.append(
            {
                "chapter_number": chapter_number,
                "chapter_title": unit["chapter_title"],
                "section_number": section_number,
                "section_title": unit["section_title"],
                "image_path": str(image_path),
                "audio_path": str(audio_path),
                "video_path": str(video_path),
                "caption_path": str(caption_path) if caption_path else None,
            }
        )

    story_slug = slugify(story_dir.name) or "story"
    if add_subtitles and subtitle_style == "lower_band":
        final_name = f"{story_slug}_full_subtitled_lower_band.mp4"
    elif add_subtitles and subtitle_style == "word_groups":
        final_name = f"{story_slug}_full_word_groups.mp4"
    else:
        final_name = f"{story_slug}_full_subtitled.mp4" if add_subtitles else f"{story_slug}_full.mp4"
    final_video_path = final_dir / final_name
    concat_videos(chapter_video_paths, final_video_path)

    manifest = {
        "story_title": payload.get("title"),
        "story_path": str(story_path),
        "voice": voice,
        "tts_model": tts_model,
        "add_subtitles": add_subtitles,
        "subtitle_style": subtitle_style if add_subtitles else None,
        "visual_unit_count": len(chapter_results),
        "units": chapter_results,
        "final_video_path": str(final_video_path),
    }
    write_json_file(story_dir / "video_manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose story chapter videos and a final concatenated MP4.")
    parser.add_argument("--story-dir", required=True, help="Selected story directory containing story.json, images/, and audio/.")
    parser.add_argument("--voice", default=DEFAULT_TTS_VOICE, help=f"TTS voice to use. Default: {DEFAULT_TTS_VOICE}")
    parser.add_argument("--tts-model", default=DEFAULT_TTS_MODEL, help=f"TTS model to use. Default: {DEFAULT_TTS_MODEL}")
    parser.add_argument("--add-subtitles", action="store_true", help="Overlay cinematic scrolling chapter text on videos.")
    parser.add_argument(
        "--subtitle-style",
        default=DEFAULT_SUBTITLE_STYLE,
        choices=["scroll_full", "lower_band", "word_groups"],
        help="Subtitle layout style when --add-subtitles is enabled.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_story_video(
        story_dir=Path(args.story_dir),
        voice=args.voice,
        tts_model=args.tts_model,
        add_subtitles=args.add_subtitles,
        subtitle_style=args.subtitle_style,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
