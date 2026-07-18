# Multimodal Autonomous Content Creation System

This project converts a user topic into a narrated short-form video using an automated AI content pipeline.

![Autonomous Content Generator high level pipeline](project_pipeline_high_level.svg)

## What It Does

1. **User Topic**
   The user provides a topic, idea, or story direction.

2. **Story Generator**
   The system generates structured story JSON with chapters, sections, narration text, image prompts, and recurring visual entities.

3. **Parallel Asset Generation**
   Image generation creates visual scenes for each story section.
   Voice generation creates narration audio from the story text.

4. **Video Composer**
   The composer combines images, narration audio, and optional subtitles into section videos.

5. **Final Video**
   The section videos are merged into a final MP4 ready for social media use.

## Setup

1. Create a virtual environment.
2. Install the Python dependencies used by the pipeline.
3. Copy `.env.example` to `.env` and add your own API keys.

Required environment variables are listed in `.env.example`. Keep `.env` private.

## Usage

Generate a story JSON:

```bash
python story_generator.py --topic "Generate a short wisdom story about patience and ambition" --out outputs/story_001/story.json
```

Generate images for the story:

```bash
python image_generator.py --story outputs/story_001/story.json --images-dir outputs/story_001/images
```

Compose the final video:

```bash
python video_composer.py --story-dir outputs/story_001 --add-subtitles
```

## Outputs

Generated artifacts are written under `outputs/`, including story JSON, images, audio, captions, manifests, logs, and final MP4 files. That folder is intentionally ignored by Git because it can contain large media files, API logs, and reproducible generated data.
