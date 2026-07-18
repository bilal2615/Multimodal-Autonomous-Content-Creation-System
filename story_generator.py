import argparse
import json
import sys
from pathlib import Path
from typing import Any

from openrouter_utils import (
    OPENROUTER_CHAT_URL,
    OpenRouterAPIError,
    get_openrouter_paid_key,
    get_openrouter_text_key,
    post_json,
    write_json_file,
)
from story_utils import iter_story_visual_units


DEFAULT_MODEL = "openai/gpt-oss-20b:free"
FREE_MODEL_FALLBACKS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-26b-a4b-it:free",
]

PROMPT_TEMPLATE = """You are an expert story generation agent for AI-generated narrated videos.

Your goal is to create a story that is emotionally engaging, visually rich, slightly surprising, and easy to convert into narration, images, and video.

Return ONLY valid JSON. Do not output markdown, commentary, explanations, or extra text.

## General Rules

* Follow the JSON schema exactly.
* Output valid JSON only.
* Do not add keys outside the schema.
* Escape all strings correctly.
* Keep chapter numbers sequential starting from 1.
* Keep section numbers sequential inside each chapter starting from 1.
* Maintain consistent character appearance, setting, tone, and visual style.
* All narration_text and image_prompt values must use plain ASCII text only.
* Replace curly quotes with straight quotes.
* Replace em dashes with hyphens.
* Do not use decorative Unicode characters, emojis, symbols, or stylized fonts.
* Avoid copyrighted characters, real celebrities, explicit sexual content, graphic violence, and hate content.
* Use only straight ASCII double quotes (") for dialogue.
* Never use curly quotation marks (“ ” or ‘ ’).

---

## Story Quality Requirements

Write a complete story with:

* 3 to 5 chapters.
* 1 to 2 sections per chapter.
* Each section represents one visual moment in the video.
* If a chapter needs only one visual moment, use one section.
* If a chapter has a setup and a reveal/action moment, use two sections.

The story must include:

* A strong opening hook.
* A protagonist with a concrete goal.
* A meaningful obstacle.
* A real mistake or difficult choice.
* Rising tension.
* At least one twist, reversal, or unexpected discovery.
* A satisfying emotional climax.
* A clear wisdom lesson that emerges naturally from the story.

Avoid stories that are too generic or purely symbolic.

Do not only explain the moral. Dramatize the moral through specific events, choices, consequences, and recovery.

The protagonist should not become wise too easily. They should misunderstand something, fail, lose something, or make a flawed decision before learning.

The ending should feel earned, not preachy.

---

## Narration Requirements

* Each section narration_text should be 90 to 160 words.
* Write in flowing prose suitable for text-to-speech narration.
* Do not use screenplay format.
* Do not use bullet points.
* Do not use labels inside narration_text.
* Do not include camera directions inside narration_text.
* Use simple but vivid language.
* Prefer sensory details, physical actions, and short natural dialogue.
* Show emotion through behavior instead of explaining it directly.
* Make each chapter flow naturally into the next.
* End most chapters with curiosity, tension, or emotional momentum.

---

## Visual Style Requirements

Use this default visual style unless the user explicitly asks for another style:

"semi-realistic illustrated sketch style, hand-drawn linework, bright vibrant colors, soft cinematic lighting, detailed backgrounds, not too cartoonish, not photorealistic, not anime, not 3D render"

The images should look like polished storybook sketches with bright and vibrant coloring.

They should NOT look:

* Too cartoonish
* Hyperrealistic
* Photographic
* Anime
* 3D rendered
* Flat vector art

---

## Recurring Entity Requirements

Define all important recurring visual entities in recurring_entities.

A recurring entity can be:

* A character
* A recurring location
* A unique object
* An animal
* A vehicle
* A symbolic artifact

Every recurring entity must have:

* entity_id
* entity_type
* name
* visual_description

For every character, visual_description must include:

* Age range
* Face or notable facial feature
* Hair style and hair color
* Clothing
* Body type or posture
* One distinctive visual trait
* Overall visible personality or mood

For every recurring location, visual_description must include:

* Type of place
* Key landmarks or objects
* Color palette
* Lighting mood
* Atmosphere

For every recurring object, visual_description must include:

* Shape
* Material
* Color
* Size
* Distinctive markings or details

---

## Section Image Context Requirements

Each section must include image_entities.

image_entities is a list of recurring entity IDs that are visually present in that section image.

Only include entities that actually appear in the image.

If Alice appears in section 1 and section 3, then both section 1 and section 3 must include Alice's entity_id in image_entities.

If Alice does not appear in section 2, then do not include Alice's entity_id in section 2 image_entities.

The image_prompt for each section must include the visual descriptions of ONLY the entities listed in image_entities.

Do not include visual context for entities that are not present in the image.

This is important because the image generator will receive each section image_prompt independently.

---

## Image Prompt Requirements

Each section must have exactly one image_prompt.

Each image_prompt should describe the single most important visual moment from that section.

Each image_prompt must be 100 to 200 words.

Each image_prompt must include:

* Visual descriptions of all entities listed in image_entities
* Character appearance and clothing if characters are present
* Facial expression
* Pose or action
* Environment
* Time of day
* Lighting
* Mood
* Important objects
* Artistic style

Image prompts must:

* Keep character traits consistent across all sections.
* Use the global visual_style.
* Avoid text, subtitles, logos, watermarks, UI elements, or speech bubbles.
* Avoid showing multiple unrelated scenes in one image.
* Avoid events that happen in later sections.
* Be directly usable by an image generation model.
* Frame the scene for a wide laptop-style landscape composition suitable for 16:9 video.
* Prefer a 720p-style composition target, such as 1280x720 framing.
* Keep all depictions platform-safe and age-appropriate.
* If a child or teen appears, depict them as fully clothed, non-sexualized, non-exploitative, and not in graphic danger.
* Do not depict minors with nudity, sexualization, fetish content, abuse, self-harm, gore, or disturbing injury.
* Do not make a fictional child look like a real identifiable minor.
* Avoid hate symbols, extremist imagery, illegal acts, graphic violence, or shocking content.
* Prefer emotional storytelling, respectful body language, and safe cinematic composition over sensationalism.

---

## Output JSON Schema

{
"title": "...",
"genre": "...",
"visual_style": "...",
"recurring_entities": [
{
"entity_id": "...",
"entity_type": "character / location / object / animal / vehicle / artifact",
"name": "...",
"visual_description": "..."
}
],
"chapters": [
{
"chapter_number": 1,
"chapter_title": "...",
"sections": [
{
"section_number": 1,
"section_title": "...",
"narration_text": "...",
"image_entities": ["..."],
"image_prompt": "..."
}
]
}
]
}

User Topic:

{{USER_TOPIC}}"""


def build_prompt(user_topic: str) -> str:
    return PROMPT_TEMPLATE.replace("{{USER_TOPIC}}", user_topic.strip())


def validate_story_payload(payload: dict[str, Any]) -> None:
    for key in ["title", "genre", "visual_style", "recurring_entities", "chapters"]:
        if key not in payload:
            raise ValueError(f"Missing required field: {key}")

    if not isinstance(payload["recurring_entities"], list):
        raise ValueError("'recurring_entities' must be a list.")
    if not isinstance(payload["chapters"], list) or not payload["chapters"]:
        raise ValueError("'chapters' must be a non-empty list.")

    required_entity_fields = ["entity_id", "entity_type", "name", "visual_description"]
    for index, entity in enumerate(payload["recurring_entities"], start=1):
        if not isinstance(entity, dict):
            raise ValueError(f"Recurring entity {index} must be an object.")
        for key in required_entity_fields:
            if key not in entity:
                raise ValueError(f"Recurring entity {index} is missing required field: {key}")

    required_chapter_fields = ["chapter_number", "chapter_title", "sections"]
    required_section_fields = ["section_number", "section_title", "narration_text", "image_entities", "image_prompt"]

    for chapter_index, chapter in enumerate(payload["chapters"], start=1):
        if not isinstance(chapter, dict):
            raise ValueError(f"Chapter {chapter_index} must be an object.")
        for key in required_chapter_fields:
            if key not in chapter:
                raise ValueError(f"Chapter {chapter_index} is missing required field: {key}")
        if int(chapter["chapter_number"]) != chapter_index:
            raise ValueError(f"Chapter numbering must be sequential starting from 1. Found chapter_number={chapter['chapter_number']} at position {chapter_index}.")
        if not isinstance(chapter["sections"], list) or not chapter["sections"]:
            raise ValueError(f"Chapter {chapter_index} must contain a non-empty 'sections' list.")
        for section_index, section in enumerate(chapter["sections"], start=1):
            if not isinstance(section, dict):
                raise ValueError(f"Chapter {chapter_index} section {section_index} must be an object.")
            for key in required_section_fields:
                if key not in section:
                    raise ValueError(f"Chapter {chapter_index} section {section_index} is missing required field: {key}")
            if int(section["section_number"]) != section_index:
                raise ValueError(
                    f"Chapter {chapter_index} section numbering must be sequential starting from 1. "
                    f"Found section_number={section['section_number']} at position {section_index}."
                )
            if not isinstance(section["image_entities"], list):
                raise ValueError(f"Chapter {chapter_index} section {section_index} field 'image_entities' must be a list.")


def repair_text_encoding(value: str) -> str:
    if not any(marker in value for marker in ("ÃƒÂ¢", "ÃƒÆ’", "Ã¢â€šÂ¬Ã¢â€žÂ¢", "Ã¢â€šÂ¬")):
        return value
    try:
        return value.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return value


def repair_payload_encoding(value: Any) -> Any:
    if isinstance(value, str):
        return repair_text_encoding(value)
    if isinstance(value, list):
        return [repair_payload_encoding(item) for item in value]
    if isinstance(value, dict):
        return {key: repair_payload_encoding(item) for key, item in value.items()}
    return value


def build_model_candidates(requested_model: str, key_source: str) -> list[str]:
    if key_source != "text":
        return [requested_model]
    candidates = [requested_model, *FREE_MODEL_FALLBACKS]
    seen: set[str] = set()
    ordered: list[str] = []
    for model_name in candidates:
        if model_name in seen:
            continue
        seen.add(model_name)
        ordered.append(model_name)
    return ordered


def extract_message_content(response_data: dict[str, Any]) -> str | None:
    try:
        message = response_data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        if text_parts:
            return "\n".join(text_parts)
    return None


def generate_story(
    user_topic: str,
    model: str = DEFAULT_MODEL,
    key_source: str = "text",
    only_use_paid_openrouter: bool = False,
) -> dict[str, Any]:
    if only_use_paid_openrouter:
        key_source = "paid"

    if key_source == "paid":
        api_key = get_openrouter_paid_key()
        key_label = "openRouter_PAID"
    else:
        api_key = get_openrouter_text_key()
        key_label = "openrouterkey2"

    prompt = build_prompt(user_topic)
    candidates = build_model_candidates(model, key_source)
    last_error: Exception | None = None

    for attempt, current_model in enumerate(candidates, start=1):
        system_message = "Return only valid JSON that matches the requested schema."
        if attempt > 1:
            system_message += (
                " A previous model reply was malformed, empty, or off-schema. "
                "Return strict JSON only with chapters, sections, recurring_entities, image_entities, and image_prompt fields present."
            )

        body = {
            "model": current_model,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 2200,
            "temperature": 0.8,
            "reasoning_effort": "none",
        }

        try:
            response_data = post_json(
                OPENROUTER_CHAT_URL,
                body,
                api_key,
                key_label=key_label,
                timeout=120,
            )
        except OpenRouterAPIError as exc:
            last_error = exc
            continue

        content = extract_message_content(response_data)
        if not content or not content.strip():
            last_error = RuntimeError(f"Model returned empty or non-text content: {response_data}")
            continue

        try:
            story_payload = json.loads(content)
        except json.JSONDecodeError:
            last_error = RuntimeError(f"Model returned non-JSON content: {content}")
            continue

        story_payload = repair_payload_encoding(story_payload)
        try:
            validate_story_payload(story_payload)
        except ValueError as exc:
            last_error = exc
            continue
        return story_payload

    raise RuntimeError(str(last_error)) if last_error else RuntimeError("Story generation failed.")


def build_story_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    raw_json = json.dumps(payload, ensure_ascii=False)
    units = iter_story_visual_units(payload)
    narration_word_counts = [len(unit["narration_text"].split()) for unit in units]
    prompt_word_counts = [len(unit["image_prompt"].split()) for unit in units]
    return {
        "title": payload.get("title"),
        "chapter_count": len(payload.get("chapters", [])),
        "section_count": len(units),
        "section_narration_word_counts": narration_word_counts,
        "section_image_prompt_word_counts": prompt_word_counts,
        "total_narration_words": sum(narration_word_counts),
        "total_output_words": len(raw_json.split()),
        "total_output_characters": len(raw_json),
    }


def save_output(payload: dict[str, Any], out_path: Path) -> None:
    write_json_file(out_path, payload)
    metrics_path = out_path.parent / f"{out_path.stem}.metrics.json"
    write_json_file(metrics_path, build_story_metrics(payload))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a section-based story JSON via OpenRouter.")
    parser.add_argument("--topic", required=True, help="User topic for the story.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenRouter model slug. Default: {DEFAULT_MODEL}")
    parser.add_argument("--out", help="Optional path to save the generated JSON.")
    parser.add_argument("--key-source", default="text", choices=["text", "paid"], help="Which OpenRouter key to use. Default: text")
    parser.add_argument(
        "--only-use-paid-openrouter",
        action="store_true",
        help="Force story generation to use the paid OpenRouter key only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = generate_story(
        args.topic,
        model=args.model,
        key_source=args.key_source,
        only_use_paid_openrouter=args.only_use_paid_openrouter,
    )
    if args.out:
        save_output(payload, Path(args.out))
    output = json.dumps(payload, indent=2, ensure_ascii=False)
    sys.stdout.buffer.write(output.encode("utf-8"))
    sys.stdout.buffer.write(b"\n")


if __name__ == "__main__":
    main()
