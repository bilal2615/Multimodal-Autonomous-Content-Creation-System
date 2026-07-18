import base64
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import request

from huggingface_hub import InferenceClient

from openrouter_utils import (
    OPENROUTER_IMAGES_URL,
    OpenRouterAPIError,
    get_openrouter_paid_key,
    get_required_env,
    post_json,
    write_json_file,
)
from story_utils import iter_story_visual_units


HF_LOG_FILE = Path("outputs") / "api_logs" / "hf_image_calls.jsonl"
HF_TOKEN_LABELS = ["HF_TOKEN1", "HF_TOKEN2", "HF_TOKEN3"]
DEFAULT_MODEL = "Qwen/Qwen-Image"
DEFAULT_OPENROUTER_FALLBACK_MODEL = "x-ai/grok-imagine-image-quality"
DEFAULT_ONLY_USE_PAID_OPENROUTER = True
IMAGE_POLICY_PREFIX = (
    "Platform-safe image policy requirements: "
    "Keep the scene non-sexual, non-exploitative, and suitable for public video platforms. "
    "If a child or teen appears, depict them as fictional, fully clothed, age-appropriate, non-sexualized, "
    "and not in graphic danger. Do not show child nudity, abuse, fetish content, self-harm, gore, disturbing injury, "
    "hate symbols, extremist imagery, or illegal violent acts. Do not make any character look like a real identifiable person. "
    "Keep the scene respectful, cinematic, and safe. "
    "Use a wide laptop-style landscape composition suitable for 16:9 video, with a 720p-style framing target such as 1280x720. "
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_hf_log(entry: dict[str, Any]) -> None:
    HF_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HF_LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_log_entry(
    *,
    status: str,
    token_label: str,
    model: str,
    prompt: str,
    output_path: str,
    error_message: str | None = None,
) -> dict[str, Any]:
    entry = {
        "timestamp_utc": utc_now_iso(),
        "status": status,
        "token_label": token_label,
        "model": model,
        "prompt": prompt,
        "output_path": output_path,
    }
    if error_message:
        entry["error"] = error_message
    return entry


def normalize_output_path(out_path: Path) -> Path:
    if out_path.suffix:
        return out_path
    return out_path.with_suffix(".png")


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return cleaned or "image"


def build_safe_image_prompt(prompt: str) -> str:
    cleaned = " ".join(prompt.split()).strip()
    return f"{IMAGE_POLICY_PREFIX}{cleaned}"


def get_hf_tokens() -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for label in HF_TOKEN_LABELS:
        try:
            token = get_required_env(label)
        except RuntimeError:
            continue
        tokens.append((label, token))
    if not tokens:
        raise RuntimeError("Missing HF_TOKEN1, HF_TOKEN2, and HF_TOKEN3 in .env or environment.")
    return tokens


def build_image_manifest(
    *,
    status: str,
    backend: str,
    prompt: str,
    model: str,
    token_label: str | None,
    out_path: Path,
    error_message: str | None = None,
) -> dict[str, Any]:
    manifest = {
        "status": status,
        "backend": backend,
        "model": model,
        "prompt": prompt,
        "output_path": str(out_path),
    }
    if token_label is not None:
        manifest["token_label"] = token_label
    if error_message:
        manifest["error"] = error_message
    return manifest


def write_prompt_only_manifest(
    *,
    prompt: str,
    out_path: Path,
    model: str,
    backend: str,
    error_message: str,
) -> dict[str, Any]:
    manifest = build_image_manifest(
        status="prompt_only",
        backend=backend,
        prompt=prompt,
        model=model,
        token_label=None,
        out_path=out_path,
        error_message=error_message,
    )
    write_json_file(out_path.parent / f"{out_path.stem}.image_request.json", manifest)
    return manifest


def save_bytes_to_file(payload: bytes, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)


def download_binary_file(url: str) -> bytes:
    with request.urlopen(url, timeout=120) as response:
        return response.read()


def generate_image_via_openrouter(
    prompt: str,
    out_path: Path,
    model: str = DEFAULT_OPENROUTER_FALLBACK_MODEL,
) -> dict[str, Any]:
    safe_prompt = build_safe_image_prompt(prompt)
    body = {
        "model": model,
        "prompt": safe_prompt,
        "n": 1,
        "resolution": "1K",
    }
    response_data = post_json(
        OPENROUTER_IMAGES_URL,
        body,
        get_openrouter_paid_key(),
        key_label="openRouter_PAID",
        timeout=180,
    )

    try:
        image_data = response_data["data"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected OpenRouter image response format: {response_data}") from exc

    image_bytes: bytes | None = None
    if isinstance(image_data, dict):
        if isinstance(image_data.get("b64_json"), str):
            image_bytes = base64.b64decode(image_data["b64_json"])
        elif isinstance(image_data.get("url"), str):
            image_bytes = download_binary_file(image_data["url"])

    if not image_bytes:
        raise RuntimeError(f"OpenRouter image response did not contain image bytes: {response_data}")

    save_bytes_to_file(image_bytes, out_path)
    manifest = build_image_manifest(
        status="generated",
        backend="openrouter",
        prompt=safe_prompt,
        model=model,
        token_label="openRouter_PAID",
        out_path=out_path,
    )
    write_json_file(out_path.parent / f"{out_path.stem}.image_request.json", manifest)
    return manifest


def generate_image(
    prompt: str,
    out_path: Path,
    model: str = DEFAULT_MODEL,
    only_use_paid_openrouter: bool = DEFAULT_ONLY_USE_PAID_OPENROUTER,
    openrouter_model: str = DEFAULT_OPENROUTER_FALLBACK_MODEL,
) -> dict[str, Any]:
    out_path = normalize_output_path(out_path)
    safe_prompt = build_safe_image_prompt(prompt)
    last_error: str | None = None
    tokens: list[tuple[str, str]] = []

    if not only_use_paid_openrouter:
        try:
            tokens = get_hf_tokens()
        except RuntimeError as exc:
            last_error = str(exc)

    for token_label, token in tokens:
        try:
            client = InferenceClient(api_key=token)
            image = client.text_to_image(safe_prompt, model=model)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)
            manifest = build_image_manifest(
                status="generated",
                backend="huggingface",
                prompt=safe_prompt,
                model=model,
                token_label=token_label,
                out_path=out_path,
            )
            write_json_file(out_path.parent / f"{out_path.stem}.image_request.json", manifest)
            append_hf_log(
                build_log_entry(
                    status="success",
                    token_label=token_label,
                    model=model,
                    prompt=safe_prompt,
                    output_path=str(out_path),
                )
            )
            return manifest
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            append_hf_log(
                build_log_entry(
                    status="error",
                    token_label=token_label,
                    model=model,
                    prompt=safe_prompt,
                    output_path=str(out_path),
                    error_message=last_error,
                )
            )
            continue

    try:
        return generate_image_via_openrouter(
            prompt=prompt,
            out_path=out_path,
            model=openrouter_model,
        )
    except (OpenRouterAPIError, RuntimeError, ValueError) as exc:
        fallback_error = f"{type(exc).__name__}: {exc}"
        if only_use_paid_openrouter:
            combined_error = f"Paid OpenRouter image generation failed: {fallback_error}"
        else:
            combined_error = (
                f"HF attempts failed. Last HF error: {last_error or 'HF image generation failed.'}. "
                f"OpenRouter fallback failed: {fallback_error}"
            )
        return write_prompt_only_manifest(
            prompt=safe_prompt,
            out_path=out_path,
            model=openrouter_model,
            backend="openrouter",
            error_message=combined_error,
        )


def generate_story_images(
    story_path: Path,
    images_dir: Path,
    model: str = DEFAULT_MODEL,
    only_use_paid_openrouter: bool = DEFAULT_ONLY_USE_PAID_OPENROUTER,
    openrouter_model: str = DEFAULT_OPENROUTER_FALLBACK_MODEL,
) -> dict[str, Any]:
    payload = json.loads(story_path.read_text(encoding="utf-8"))
    manifests: list[dict[str, Any]] = []
    units = iter_story_visual_units(payload)

    for unit in units:
        chapter_number = int(unit["chapter_number"])
        section_number = int(unit["section_number"])
        chapter_title = unit.get("chapter_title", f"chapter_{chapter_number}")
        section_title = unit.get("section_title", f"section_{section_number}")
        filename = (
            f"chapter_{chapter_number:02d}_section_{section_number:02d}_"
            f"{slugify(section_title)}.png"
        )
        out_path = images_dir / filename
        manifest = generate_image(
            prompt=unit["image_prompt"],
            out_path=out_path,
            model=model,
            only_use_paid_openrouter=only_use_paid_openrouter,
            openrouter_model=openrouter_model,
        )
        manifest["chapter_number"] = chapter_number
        manifest["chapter_title"] = chapter_title
        manifest["section_number"] = section_number
        manifest["section_title"] = section_title
        manifests.append(manifest)

    batch_manifest = {
        "story_title": payload.get("title"),
        "story_path": str(story_path),
        "model": openrouter_model if only_use_paid_openrouter else model,
        "only_use_paid_openrouter": only_use_paid_openrouter,
        "image_count": len(manifests),
        "images": manifests,
    }
    write_json_file(images_dir / "images_manifest.json", batch_manifest)
    return batch_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate story images via OpenRouter or Hugging Face.")
    parser.add_argument("--prompt", help="Single image prompt to generate.")
    parser.add_argument("--out", help="Path to save a single generated image.")
    parser.add_argument("--story", help="Path to story.json for chapter image generation.")
    parser.add_argument("--images-dir", help="Directory to save story chapter images.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face image model id. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--openrouter-model",
        default=DEFAULT_OPENROUTER_FALLBACK_MODEL,
        help=f"OpenRouter image model id for paid generation/fallback. Default: {DEFAULT_OPENROUTER_FALLBACK_MODEL}",
    )
    parser.add_argument(
        "--only-use-paid-openrouter",
        action="store_true",
        help="Generate images only with the paid OpenRouter key. This is the default behavior.",
    )
    parser.add_argument(
        "--allow-hf-fallback",
        action="store_true",
        help="Allow Hugging Face tokens first, then fall back to the paid OpenRouter key.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    only_use_paid_openrouter = True
    if args.allow_hf_fallback:
        only_use_paid_openrouter = False
    if args.only_use_paid_openrouter:
        only_use_paid_openrouter = True

    if args.story:
        if not args.images_dir:
            raise RuntimeError("--images-dir is required when using --story.")
        manifest = generate_story_images(
            story_path=Path(args.story),
            images_dir=Path(args.images_dir),
            model=args.model,
            only_use_paid_openrouter=only_use_paid_openrouter,
            openrouter_model=args.openrouter_model,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    if not args.prompt or not args.out:
        raise RuntimeError("For single-image generation, both --prompt and --out are required.")

    manifest = generate_image(
        prompt=args.prompt,
        out_path=Path(args.out),
        model=args.model,
        only_use_paid_openrouter=only_use_paid_openrouter,
        openrouter_model=args.openrouter_model,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
