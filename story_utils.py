from typing import Any


def story_uses_sections(payload: dict[str, Any]) -> bool:
    chapters = payload.get("chapters", [])
    return bool(chapters and isinstance(chapters[0], dict) and "sections" in chapters[0])


def iter_story_visual_units(payload: dict[str, Any]) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    chapters = payload.get("chapters", [])

    if story_uses_sections(payload):
        for chapter in chapters:
            chapter_number = int(chapter["chapter_number"])
            chapter_title = chapter.get("chapter_title", f"chapter_{chapter_number}")
            for section in chapter.get("sections", []):
                section_number = int(section["section_number"])
                section_title = section.get("section_title", f"section_{section_number}")
                units.append(
                    {
                        "chapter_number": chapter_number,
                        "chapter_title": chapter_title,
                        "section_number": section_number,
                        "section_title": section_title,
                        "narration_text": section["narration_text"],
                        "image_prompt": section["image_prompt"],
                        "image_entities": section.get("image_entities", []),
                    }
                )
        return units

    for chapter in chapters:
        chapter_number = int(chapter["chapter_number"])
        chapter_title = chapter.get("chapter_title", f"chapter_{chapter_number}")
        units.append(
            {
                "chapter_number": chapter_number,
                "chapter_title": chapter_title,
                "section_number": 1,
                "section_title": chapter_title,
                "narration_text": chapter["narration_text"],
                "image_prompt": chapter["image_prompt"],
                "image_entities": [],
            }
        )
    return units
