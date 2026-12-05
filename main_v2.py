#!/usr/bin/env python3
"""Pipeline 1 v2 (Converter): Web Novel → Structured VN Script.

Validated stages: 0 (preprocessing), 1 (character inventory), 2 (boundary detection),
3 (cue annotation), 4 (speaker attribution), 5 (dialogue normalization)

Usage:
    python main_v2.py path/to/novel.txt --stage 0          # Single file
    python main_v2.py path/to/novel_folder/ --stage 0      # Folder (one file per chapter)
    python main_v2.py path/to/novel.txt --stage 0 -o out.json
    python main_v2.py --config configs/pipeline1.yaml path/to/novel.txt --stage 0
    python main_v2.py path/to/novel.txt --stage 1          # Stage 0 + 1
    python main_v2.py path/to/novel.txt --stage 2          # Stage 0 + 1 + 2
    python main_v2.py path/to/novel.txt --stage 3          # Stage 0 + 1 + 2 + 3
    python main_v2.py path/to/novel.txt --stage 4          # Stage 0 + 1 + 2 + 3 + 4
    python main_v2.py path/to/novel.txt --stage 5          # Stage 0 + 1 + 2 + 3 + 4 + 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from src.converterv2.c0_preprocess import preprocess
from src.converterv2.c1_inventory import build_inventory, CharacterConfig
from src.converterv2.c2_boundary import split_boundary, BoundaryConfig
from src.converterv2.c3_cues import annotate_cues, CuesConfig
from src.converterv2.c4_speakers import assign_speakers, SpeakerConfig
from src.converterv2.c5_dialogue import attributed_to_dialogue
from src.converterv2.config import load_config, PipelineConfig
from src.converterv2.models import AttributedLine, DialogueLine


def run_stage0(config: PipelineConfig, source: str, is_text: bool = False) -> dict:
    """Run Stage 0: Preprocessing."""
    print(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    print(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    print(f"Paragraphs: {total_paras}")
    print(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    # Build output
    output = {
        "stage": 0,
        "chapters": [
            {
                "index": c.index,
                "title": c.title,
                "paragraphs": [
                    {
                        "index": p.index,
                        "text": p.text,
                        "scene_break_before": p.scene_break_before,
                    }
                    for p in c.paragraphs
                ],
            }
            for c in prep_result.chapters
        ],
        "drop_log": [
            {
                "chapter": d.chapter,
                "paragraph": d.paragraph,
                "reason": d.reason,
                "text_preview": d.text_preview,
                "pattern_matched": d.pattern_matched,
            }
            for d in prep_result.drop_log
        ],
    }

    return output


def run_stage1(config: PipelineConfig, source: str, is_text: bool = False) -> dict:
    """Run Stage 0 + 1: Preprocessing + Character Inventory."""
    print(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    print(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    print(f"Paragraphs: {total_paras}")
    print(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    # Stage 1: Character Inventory
    char_config = CharacterConfig(
        ner_model=config.characters.ner_model,
        coref_model=config.characters.coref_model,
        fuzzy_threshold=config.characters.fuzzy_threshold,
        title_prefixes=config.characters.title_prefixes,
        min_mentions_for_character=config.characters.min_mentions_for_character,
        role_patterns=config.characters.role_patterns,
        narrator_detection=config.characters.narrator_detection,
        narrator_min_consistency=config.characters.narrator_min_consistency,
    )
    inventory = build_inventory(prep_result, char_config)

    print(f"\nCharacters found: {len(inventory.characters)}")
    for c in inventory.characters:
        print(f"  {c.canonical_name} ({c.kind}): {c.mention_count()} mentions, aliases={c.aliases[:5]}")

    if inventory.narrator_id:
        narrator = next((c for c in inventory.characters if c.id == inventory.narrator_id), None)
        if narrator:
            print(f"Narrator: {narrator.canonical_name}")
    else:
        print("Narrator: None")

    print(f"Registry entries: {len(inventory.registry)}")
    print(f"Mention index entries: {len(inventory.mention_index)}")

    # Build output
    output = {
        "stage": 1,
        "chapters": [
            {
                "index": c.index,
                "title": c.title,
                "paragraphs": [
                    {
                        "index": p.index,
                        "text": p.text,
                        "scene_break_before": p.scene_break_before,
                    }
                    for p in c.paragraphs
                ],
            }
            for c in prep_result.chapters
        ],
        "drop_log": [
            {
                "chapter": d.chapter,
                "paragraph": d.paragraph,
                "reason": d.reason,
                "text_preview": d.text_preview,
                "pattern_matched": d.pattern_matched,
            }
            for d in prep_result.drop_log
        ],
        "characters": [
            {
                "id": c.id,
                "canonical_name": c.canonical_name,
                "display_name": c.display_name,
                "speaker_label": c.speaker_label,
                "kind": c.kind,
                "aliases": c.aliases,
                "mentions": c.mention_count(),
                "first_person": c.first_person,
            }
            for c in inventory.characters
        ],
        "narrator_id": inventory.narrator_id,
        "registry": {k: v.id for k, v in inventory.registry.items()},
        "mention_index": [
            {
                "text": m.text,
                "chapter": m.chapter,
                "paragraph": m.paragraph,
                "line_idx": m.line_idx,
                "char_start": m.char_start,
                "char_end": m.char_end,
                "is_pronoun": m.is_pronoun,
                "resolved_to": m.resolved_to,
            }
            for m in inventory.mention_index
        ],
    }

    return output


def run_stage2(config: PipelineConfig, source: str, is_text: bool = False) -> dict:
    """Run Stage 0 + 1 + 2: Preprocessing + Character Inventory + Boundary Detection."""
    print(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    print(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    print(f"Paragraphs: {total_paras}")
    print(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    # Stage 1: Character Inventory
    char_config = CharacterConfig(
        ner_model=config.characters.ner_model,
        coref_model=config.characters.coref_model,
        fuzzy_threshold=config.characters.fuzzy_threshold,
        title_prefixes=config.characters.title_prefixes,
        min_mentions_for_character=config.characters.min_mentions_for_character,
        role_patterns=config.characters.role_patterns,
        narrator_detection=config.characters.narrator_detection,
        narrator_min_consistency=config.characters.narrator_min_consistency,
    )
    inventory = build_inventory(prep_result, char_config)

    print(f"\nCharacters found: {len(inventory.characters)}")
    for c in inventory.characters:
        print(f"  {c.canonical_name} ({c.kind}): {c.mention_count()} mentions, aliases={c.aliases[:5]}")

    if inventory.narrator_id:
        narrator = next((c for c in inventory.characters if c.id == inventory.narrator_id), None)
        if narrator:
            print(f"Narrator: {narrator.canonical_name}")
    else:
        print("Narrator: None")

    print(f"Registry entries: {len(inventory.registry)}")
    print(f"Mention index entries: {len(inventory.mention_index)}")

    # Stage 2: Boundary Detection
    boundary_config = BoundaryConfig(
        sentence_splitter=config.boundary.sentence_splitter,
        quote_pairs=config.boundary.quote_pairs,
        custom_attribution_verbs=config.boundary.custom_attribution_verbs,
        max_attribution_distance=config.boundary.max_attribution_distance,
        scare_quote_threshold=config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep_result, boundary_config)

    # Stats
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    scare = [b for b in beats if b.scare_quote]
    italic = [b for b in beats if b.italic]
    narration = [b for b in beats if not b.quoted and not b.scare_quote and not b.italic]
    grouped = [b for b in beats if b.group_id is not None]
    scene_breaks = [b for b in beats if b.scene_break_before]

    print(f"\nLines (Corpus B): {len(beats)}")
    print(f"  Dialogue: {len(quoted)}")
    print(f"  Scare quotes: {len(scare)}")
    print(f"  Thoughts (italic): {len(italic)}")
    print(f"  Narration: {len(narration)}")
    print(f"  Grouped (quote+attr): {len(grouped)}")
    print(f"  Scene breaks: {len(scene_breaks)}")

    # Build output
    output = {
        "stage": 2,
        "chapters": [
            {
                "index": c.index,
                "title": c.title,
                "paragraphs": [
                    {
                        "index": p.index,
                        "text": p.text,
                        "scene_break_before": p.scene_break_before,
                    }
                    for p in c.paragraphs
                ],
            }
            for c in prep_result.chapters
        ],
        "drop_log": [
            {
                "chapter": d.chapter,
                "paragraph": d.paragraph,
                "reason": d.reason,
                "text_preview": d.text_preview,
                "pattern_matched": d.pattern_matched,
            }
            for d in prep_result.drop_log
        ],
        "characters": [
            {
                "id": c.id,
                "canonical_name": c.canonical_name,
                "display_name": c.display_name,
                "speaker_label": c.speaker_label,
                "kind": c.kind,
                "aliases": c.aliases,
                "mentions": c.mention_count(),
                "first_person": c.first_person,
            }
            for c in inventory.characters
        ],
        "narrator_id": inventory.narrator_id,
        "registry": {k: v.id for k, v in inventory.registry.items()},
        "mention_index": [
            {
                "text": m.text,
                "chapter": m.chapter,
                "paragraph": m.paragraph,
                "line_idx": m.line_idx,
                "char_start": m.char_start,
                "char_end": m.char_end,
                "is_pronoun": m.is_pronoun,
                "resolved_to": m.resolved_to,
            }
            for m in inventory.mention_index
        ],
        "lines": [
            {
                "index": i,
                "chapter": b.chapter,
                "paragraph": b.paragraph,
                "text": b.text,
                "quoted": b.quoted,
                "italic": b.italic,
                "char_start": b.char_start,
                "char_end": b.char_end,
                "scare_quote": b.scare_quote,
                "scene_break_before": b.scene_break_before,
                "group_id": b.group_id,
                "tag_of": b.tag_of,
            }
            for i, b in enumerate(beats)
        ],
    }

    return output


def run_stage3(config: PipelineConfig, source: str, is_text: bool = False) -> dict:
    """Run Stage 0 + 1 + 2 + 3: Preprocessing + Character Inventory + Boundary Detection + Cue Annotation."""
    print(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    print(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    print(f"Paragraphs: {total_paras}")
    print(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    # Stage 1: Character Inventory
    char_config = CharacterConfig(
        ner_model=config.characters.ner_model,
        coref_model=config.characters.coref_model,
        fuzzy_threshold=config.characters.fuzzy_threshold,
        title_prefixes=config.characters.title_prefixes,
        min_mentions_for_character=config.characters.min_mentions_for_character,
        role_patterns=config.characters.role_patterns,
        narrator_detection=config.characters.narrator_detection,
        narrator_min_consistency=config.characters.narrator_min_consistency,
    )
    inventory = build_inventory(prep_result, char_config)

    print(f"\nCharacters found: {len(inventory.characters)}")
    for c in inventory.characters:
        print(f"  {c.canonical_name} ({c.kind}): {c.mention_count()} mentions, aliases={c.aliases[:5]}")

    if inventory.narrator_id:
        narrator = next((c for c in inventory.characters if c.id == inventory.narrator_id), None)
        if narrator:
            print(f"Narrator: {narrator.canonical_name}")
    else:
        print("Narrator: None")

    print(f"Registry entries: {len(inventory.registry)}")
    print(f"Mention index entries: {len(inventory.mention_index)}")

    # Stage 2: Boundary Detection
    boundary_config = BoundaryConfig(
        sentence_splitter=config.boundary.sentence_splitter,
        quote_pairs=config.boundary.quote_pairs,
        custom_attribution_verbs=config.boundary.custom_attribution_verbs,
        max_attribution_distance=config.boundary.max_attribution_distance,
        scare_quote_threshold=config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep_result, boundary_config)

    # Stats
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    scare = [b for b in beats if b.scare_quote]
    italic = [b for b in beats if b.italic]
    narration = [b for b in beats if not b.quoted and not b.scare_quote and not b.italic]
    grouped = [b for b in beats if b.group_id is not None]
    scene_breaks = [b for b in beats if b.scene_break_before]

    print(f"\nLines (Corpus B): {len(beats)}")
    print(f"  Dialogue: {len(quoted)}")
    print(f"  Scare quotes: {len(scare)}")
    print(f"  Thoughts (italic): {len(italic)}")
    print(f"  Narration: {len(narration)}")
    print(f"  Grouped (quote+attr): {len(grouped)}")
    print(f"  Scene breaks: {len(scene_breaks)}")

    # Stage 3: Cue Annotation
    cues_config = CuesConfig(
        mention_linking=config.cues.mention_linking,
        setting=config.cues.setting,
        time=config.cues.time,
        pov=config.cues.pov,
    )
    cues = annotate_cues(beats, inventory, cues_config)

    # Stats for cues
    mention_lines = [c for c in cues if c.mentions]
    loc_lines = [c for c in cues if c.loc_cue]
    time_lines = [c for c in cues if c.time_cue]
    pov_lines = [c for c in cues if c.pov_character]

    print(f"\nCued Lines (Corpus C): {len(cues)}")
    print(f"  Lines with mentions: {len(mention_lines)}")
    print(f"  Lines with location cue: {len(loc_lines)}")
    print(f"  Lines with time cue: {len(time_lines)}")
    print(f"  Lines with POV: {len(pov_lines)}")

    # Build output
    output = {
        "stage": 3,
        "chapters": [
            {
                "index": c.index,
                "title": c.title,
                "paragraphs": [
                    {
                        "index": p.index,
                        "text": p.text,
                        "scene_break_before": p.scene_break_before,
                    }
                    for p in c.paragraphs
                ],
            }
            for c in prep_result.chapters
        ],
        "drop_log": [
            {
                "chapter": d.chapter,
                "paragraph": d.paragraph,
                "reason": d.reason,
                "text_preview": d.text_preview,
                "pattern_matched": d.pattern_matched,
            }
            for d in prep_result.drop_log
        ],
        "characters": [
            {
                "id": c.id,
                "canonical_name": c.canonical_name,
                "display_name": c.display_name,
                "speaker_label": c.speaker_label,
                "kind": c.kind,
                "aliases": c.aliases,
                "mentions": c.mention_count(),
                "first_person": c.first_person,
            }
            for c in inventory.characters
        ],
        "narrator_id": inventory.narrator_id,
        "registry": {k: v.id for k, v in inventory.registry.items()},
        "mention_index": [
            {
                "text": m.text,
                "chapter": m.chapter,
                "paragraph": m.paragraph,
                "line_idx": m.line_idx,
                "char_start": m.char_start,
                "char_end": m.char_end,
                "is_pronoun": m.is_pronoun,
                "resolved_to": m.resolved_to,
            }
            for m in inventory.mention_index
        ],
        "lines": [
            {
                "index": i,
                "chapter": cl.raw_line.chapter,
                "paragraph": cl.raw_line.paragraph,
                "text": cl.raw_line.text,
                "quoted": cl.raw_line.quoted,
                "italic": cl.raw_line.italic,
                "char_start": cl.raw_line.char_start,
                "char_end": cl.raw_line.char_end,
                "scare_quote": cl.raw_line.scare_quote,
                "scene_break_before": cl.raw_line.scene_break_before,
                "group_id": cl.raw_line.group_id,
                "tag_of": cl.raw_line.tag_of,
                "mentions": [
                    {
                        "text": m.text,
                        "chapter": m.chapter,
                        "paragraph": m.paragraph,
                        "line_idx": m.line_idx,
                        "char_start": m.char_start,
                        "char_end": m.char_end,
                        "is_pronoun": m.is_pronoun,
                        "resolved_to": m.resolved_to,
                    }
                    for m in cl.mentions
                ],
                "loc_cue": cl.loc_cue,
                "loc_inherited": cl.loc_inherited,
                "time_cue": cl.time_cue.value if cl.time_cue else None,
                "time_inherited": cl.time_inherited,
                "pov_character": cl.pov_character,
            }
            for i, cl in enumerate(cues)
        ],
    }

    return output


def run_stage4(config: PipelineConfig, source: str, is_text: bool = False) -> dict:
    """Run Stage 0 + 1 + 2 + 3 + 4: Full pipeline up to Speaker Attribution."""
    print(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    print(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    print(f"Paragraphs: {total_paras}")
    print(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    # Stage 1: Character Inventory
    char_config = CharacterConfig(
        ner_model=config.characters.ner_model,
        coref_model=config.characters.coref_model,
        fuzzy_threshold=config.characters.fuzzy_threshold,
        title_prefixes=config.characters.title_prefixes,
        min_mentions_for_character=config.characters.min_mentions_for_character,
        role_patterns=config.characters.role_patterns,
        narrator_detection=config.characters.narrator_detection,
        narrator_min_consistency=config.characters.narrator_min_consistency,
    )
    inventory = build_inventory(prep_result, char_config)

    print(f"\nCharacters found: {len(inventory.characters)}")
    for c in inventory.characters:
        print(f"  {c.canonical_name} ({c.kind}): {c.mention_count()} mentions, aliases={c.aliases[:5]}")

    if inventory.narrator_id:
        narrator = next((c for c in inventory.characters if c.id == inventory.narrator_id), None)
        if narrator:
            print(f"Narrator: {narrator.canonical_name}")
    else:
        print("Narrator: None")

    print(f"Registry entries: {len(inventory.registry)}")
    print(f"Mention index entries: {len(inventory.mention_index)}")

    # Stage 2: Boundary Detection
    boundary_config = BoundaryConfig(
        sentence_splitter=config.boundary.sentence_splitter,
        quote_pairs=config.boundary.quote_pairs,
        custom_attribution_verbs=config.boundary.custom_attribution_verbs,
        max_attribution_distance=config.boundary.max_attribution_distance,
        scare_quote_threshold=config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep_result, boundary_config)

    # Stats
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    scare = [b for b in beats if b.scare_quote]
    italic = [b for b in beats if b.italic]
    narration = [b for b in beats if not b.quoted and not b.scare_quote and not b.italic]
    grouped = [b for b in beats if b.group_id is not None]
    scene_breaks = [b for b in beats if b.scene_break_before]

    print(f"\nLines (Corpus B): {len(beats)}")
    print(f"  Dialogue: {len(quoted)}")
    print(f"  Scare quotes: {len(scare)}")
    print(f"  Thoughts (italic): {len(italic)}")
    print(f"  Narration: {len(narration)}")
    print(f"  Grouped (quote+attr): {len(grouped)}")
    print(f"  Scene breaks: {len(scene_breaks)}")

    # Stage 3: Cue Annotation
    cues_config = CuesConfig(
        mention_linking=config.cues.mention_linking,
        setting=config.cues.setting,
        time=config.cues.time,
        pov=config.cues.pov,
    )
    cues = annotate_cues(beats, inventory, cues_config)

    # Stats for cues
    mention_lines = [c for c in cues if c.mentions]
    loc_lines = [c for c in cues if c.loc_cue]
    time_lines = [c for c in cues if c.time_cue]
    pov_lines = [c for c in cues if c.pov_character]

    print(f"\nCued Lines (Corpus C): {len(cues)}")
    print(f"  Lines with mentions: {len(mention_lines)}")
    print(f"  Lines with location cue: {len(loc_lines)}")
    print(f"  Lines with time cue: {len(time_lines)}")
    print(f"  Lines with POV: {len(pov_lines)}")

    # Stage 4: Speaker Attribution
    speaker_config = SpeakerConfig(
        attribution_window=config.speaker.attribution_window,
        use_alternation=config.speaker.use_alternation,
        min_confidence=config.speaker.min_confidence,
        llm_fallback=config.speaker.llm_fallback,
        llm_model=config.speaker.llm_model,
        llm_confidence_threshold=config.speaker.llm_confidence_threshold,
    )
    attributed = assign_speakers(cues, inventory.characters, inventory, speaker_config)

    # Stats for attribution
    dialogue_lines = [a for a in attributed if a.speaker_id]
    methods = {}
    for a in attributed:
        if a.speaker_method:
            methods[a.speaker_method] = methods.get(a.speaker_method, 0) + 1

    print(f"\nAttributed Lines (Corpus D): {len(attributed)}")
    print(f"  Dialogue lines with speaker: {len(dialogue_lines)}")
    print(f"  Attribution methods: {methods}")

    # Build output
    output = {
        "stage": 4,
        "chapters": [
            {
                "index": c.index,
                "title": c.title,
                "paragraphs": [
                    {
                        "index": p.index,
                        "text": p.text,
                        "scene_break_before": p.scene_break_before,
                    }
                    for p in c.paragraphs
                ],
            }
            for c in prep_result.chapters
        ],
        "drop_log": [
            {
                "chapter": d.chapter,
                "paragraph": d.paragraph,
                "reason": d.reason,
                "text_preview": d.text_preview,
                "pattern_matched": d.pattern_matched,
            }
            for d in prep_result.drop_log
        ],
        "characters": [
            {
                "id": c.id,
                "canonical_name": c.canonical_name,
                "display_name": c.display_name,
                "speaker_label": c.speaker_label,
                "kind": c.kind,
                "aliases": c.aliases,
                "mentions": c.mention_count(),
                "first_person": c.first_person,
            }
            for c in inventory.characters
        ],
        "narrator_id": inventory.narrator_id,
        "registry": {k: v.id for k, v in inventory.registry.items()},
        "mention_index": [
            {
                "text": m.text,
                "chapter": m.chapter,
                "paragraph": m.paragraph,
                "line_idx": m.line_idx,
                "char_start": m.char_start,
                "char_end": m.char_end,
                "is_pronoun": m.is_pronoun,
                "resolved_to": m.resolved_to,
            }
            for m in inventory.mention_index
        ],
        "lines": [
            {
                "index": i,
                "chapter": al.cued_line.raw_line.chapter,
                "paragraph": al.cued_line.raw_line.paragraph,
                "text": al.cued_line.raw_line.text,
                "quoted": al.cued_line.raw_line.quoted,
                "italic": al.cued_line.raw_line.italic,
                "char_start": al.cued_line.raw_line.char_start,
                "char_end": al.cued_line.raw_line.char_end,
                "scare_quote": al.cued_line.raw_line.scare_quote,
                "scene_break_before": al.cued_line.raw_line.scene_break_before,
                "group_id": al.cued_line.raw_line.group_id,
                "tag_of": al.cued_line.raw_line.tag_of,
                "mentions": [
                    {
                        "text": m.text,
                        "chapter": m.chapter,
                        "paragraph": m.paragraph,
                        "line_idx": m.line_idx,
                        "char_start": m.char_start,
                        "char_end": m.char_end,
                        "is_pronoun": m.is_pronoun,
                        "resolved_to": m.resolved_to,
                    }
                    for m in al.cued_line.mentions
                ],
                "loc_cue": al.cued_line.loc_cue,
                "loc_inherited": al.cued_line.loc_inherited,
                "time_cue": al.cued_line.time_cue.value if al.cued_line.time_cue else None,
                "time_inherited": al.cued_line.time_inherited,
                "pov_character": al.cued_line.pov_character,
                "speaker_id": al.speaker_id,
                "speaker_conf": al.speaker_conf,
                "speaker_method": al.speaker_method,
            }
            for i, al in enumerate(attributed)
        ],
    }

    return output


def run_stage5(config: PipelineConfig, source: str, is_text: bool = False) -> dict:
    """Run Stage 0 + 1 + 2 + 3 + 4 + 5: Full pipeline up to Dialogue Normalization."""
    print(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    print(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    print(f"Paragraphs: {total_paras}")
    print(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    # Stage 1: Character Inventory
    char_config = CharacterConfig(
        ner_model=config.characters.ner_model,
        coref_model=config.characters.coref_model,
        fuzzy_threshold=config.characters.fuzzy_threshold,
        title_prefixes=config.characters.title_prefixes,
        min_mentions_for_character=config.characters.min_mentions_for_character,
        role_patterns=config.characters.role_patterns,
        narrator_detection=config.characters.narrator_detection,
        narrator_min_consistency=config.characters.narrator_min_consistency,
    )
    inventory = build_inventory(prep_result, char_config)

    print(f"\nCharacters found: {len(inventory.characters)}")
    for c in inventory.characters:
        print(f"  {c.canonical_name} ({c.kind}): {c.mention_count()} mentions, aliases={c.aliases[:5]}")

    if inventory.narrator_id:
        narrator = next((c for c in inventory.characters if c.id == inventory.narrator_id), None)
        if narrator:
            print(f"Narrator: {narrator.canonical_name}")
    else:
        print("Narrator: None")

    print(f"Registry entries: {len(inventory.registry)}")
    print(f"Mention index entries: {len(inventory.mention_index)}")

    # Stage 2: Boundary Detection
    boundary_config = BoundaryConfig(
        sentence_splitter=config.boundary.sentence_splitter,
        quote_pairs=config.boundary.quote_pairs,
        custom_attribution_verbs=config.boundary.custom_attribution_verbs,
        max_attribution_distance=config.boundary.max_attribution_distance,
        scare_quote_threshold=config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep_result, boundary_config)

    # Stats
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    scare = [b for b in beats if b.scare_quote]
    italic = [b for b in beats if b.italic]
    narration = [b for b in beats if not b.quoted and not b.scare_quote and not b.italic]
    grouped = [b for b in beats if b.group_id is not None]
    scene_breaks = [b for b in beats if b.scene_break_before]

    print(f"\nLines (Corpus B): {len(beats)}")
    print(f"  Dialogue: {len(quoted)}")
    print(f"  Scare quotes: {len(scare)}")
    print(f"  Thoughts (italic): {len(italic)}")
    print(f"  Narration: {len(narration)}")
    print(f"  Grouped (quote+attr): {len(grouped)}")
    print(f"  Scene breaks: {len(scene_breaks)}")

    # Stage 3: Cue Annotation
    cues_config = CuesConfig(
        mention_linking=config.cues.mention_linking,
        setting=config.cues.setting,
        time=config.cues.time,
        pov=config.cues.pov,
    )
    cues = annotate_cues(beats, inventory, cues_config)

    # Stats for cues
    mention_lines = [c for c in cues if c.mentions]
    loc_lines = [c for c in cues if c.loc_cue]
    time_lines = [c for c in cues if c.time_cue]
    pov_lines = [c for c in cues if c.pov_character]

    print(f"\nCued Lines (Corpus C): {len(cues)}")
    print(f"  Lines with mentions: {len(mention_lines)}")
    print(f"  Lines with location cue: {len(loc_lines)}")
    print(f"  Lines with time cue: {len(time_lines)}")
    print(f"  Lines with POV: {len(pov_lines)}")

    # Stage 4: Speaker Attribution
    speaker_config = SpeakerConfig(
        attribution_window=config.speaker.attribution_window,
        use_alternation=config.speaker.use_alternation,
        min_confidence=config.speaker.min_confidence,
        llm_fallback=config.speaker.llm_fallback,
        llm_model=config.speaker.llm_model,
        llm_confidence_threshold=config.speaker.llm_confidence_threshold,
    )
    attributed = assign_speakers(cues, inventory.characters, inventory, speaker_config)

    # Stats for attribution
    dialogue_lines = [a for a in attributed if a.speaker_id]
    methods = {}
    for a in attributed:
        if a.speaker_method:
            methods[a.speaker_method] = methods.get(a.speaker_method, 0) + 1

    print(f"\nAttributed Lines (Corpus D): {len(attributed)}")
    print(f"  Dialogue lines with speaker: {len(dialogue_lines)}")
    print(f"  Attribution methods: {methods}")

    # Stage 5: Dialogue Normalization
    dialogue = attributed_to_dialogue(attributed, config.dialogue)

    # Stats for dialogue
    kind_counts = {}
    for dl in dialogue:
        kind_counts[dl.kind] = kind_counts.get(dl.kind, 0) + 1
    rewritten_count = sum(1 for dl in dialogue if dl.rewritten)
    merged_count = sum(1 for dl in dialogue if dl.stripped_tag)

    print(f"\nDialogue Lines (Corpus E): {len(dialogue)}")
    print(f"  Kind distribution: {kind_counts}")
    print(f"  Lines with stripped tags: {merged_count}")
    print(f"  Rewritten lines (D2): {rewritten_count}")

    # Build output
    output = {
        "stage": 5,
        "chapters": [
            {
                "index": c.index,
                "title": c.title,
                "paragraphs": [
                    {
                        "index": p.index,
                        "text": p.text,
                        "scene_break_before": p.scene_break_before,
                    }
                    for p in c.paragraphs
                ],
            }
            for c in prep_result.chapters
        ],
        "drop_log": [
            {
                "chapter": d.chapter,
                "paragraph": d.paragraph,
                "reason": d.reason,
                "text_preview": d.text_preview,
                "pattern_matched": d.pattern_matched,
            }
            for d in prep_result.drop_log
        ],
        "characters": [
            {
                "id": c.id,
                "canonical_name": c.canonical_name,
                "display_name": c.display_name,
                "speaker_label": c.speaker_label,
                "kind": c.kind,
                "aliases": c.aliases,
                "mentions": c.mention_count(),
                "first_person": c.first_person,
            }
            for c in inventory.characters
        ],
        "narrator_id": inventory.narrator_id,
        "registry": {k: v.id for k, v in inventory.registry.items()},
        "mention_index": [
            {
                "text": m.text,
                "chapter": m.chapter,
                "paragraph": m.paragraph,
                "line_idx": m.line_idx,
                "char_start": m.char_start,
                "char_end": m.char_end,
                "is_pronoun": m.is_pronoun,
                "resolved_to": m.resolved_to,
            }
            for m in inventory.mention_index
        ],
        "lines": [
            {
                "index": i,
                "chapter": dl.attributed_line.cued_line.raw_line.chapter,
                "paragraph": dl.attributed_line.cued_line.raw_line.paragraph,
                "text": dl.attributed_line.cued_line.raw_line.text,
                "quoted": dl.attributed_line.cued_line.raw_line.quoted,
                "italic": dl.attributed_line.cued_line.raw_line.italic,
                "char_start": dl.attributed_line.cued_line.raw_line.char_start,
                "char_end": dl.attributed_line.cued_line.raw_line.char_end,
                "scare_quote": dl.attributed_line.cued_line.raw_line.scare_quote,
                "scene_break_before": dl.attributed_line.cued_line.raw_line.scene_break_before,
                "group_id": dl.attributed_line.cued_line.raw_line.group_id,
                "tag_of": dl.attributed_line.cued_line.raw_line.tag_of,
                "mentions": [
                    {
                        "text": m.text,
                        "chapter": m.chapter,
                        "paragraph": m.paragraph,
                        "line_idx": m.line_idx,
                        "char_start": m.char_start,
                        "char_end": m.char_end,
                        "is_pronoun": m.is_pronoun,
                        "resolved_to": m.resolved_to,
                    }
                    for m in dl.attributed_line.cued_line.mentions
                ],
                "loc_cue": dl.attributed_line.cued_line.loc_cue,
                "loc_inherited": dl.attributed_line.cued_line.loc_inherited,
                "time_cue": dl.attributed_line.cued_line.time_cue.value if dl.attributed_line.cued_line.time_cue else None,
                "time_inherited": dl.attributed_line.cued_line.time_inherited,
                "pov_character": dl.attributed_line.cued_line.pov_character,
                "speaker_id": dl.attributed_line.speaker_id,
                "speaker_conf": dl.attributed_line.speaker_conf,
                "speaker_method": dl.attributed_line.speaker_method,
                "kind": dl.kind,
                "is_thought": dl.is_thought,
                "raw_text": dl.raw_text,
                "stripped_tag": dl.stripped_tag,
                "rewritten": dl.rewritten,
            }
            for i, dl in enumerate(dialogue)
        ],
    }

    return output


def main():
    parser = argparse.ArgumentParser(description="Pipeline 1 v2: Web Novel → VN Script")
    parser.add_argument("source", help="Path to novel file, folder of chapters, or raw text (with --is-text)")
    parser.add_argument("-o", "--output", help="Output JSON path")
    parser.add_argument("--config", default="configs/pipeline1.yaml", help="Config YAML path")
    parser.add_argument("--is-text", action="store_true", help="Treat source as raw text, not file path")
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3, 4, 5], help="Pipeline stage to run (0-5)")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    if args.stage == 0:
        output = run_stage0(config, args.source, is_text=args.is_text)
    elif args.stage == 1:
        output = run_stage1(config, args.source, is_text=args.is_text)
    elif args.stage == 2:
        output = run_stage2(config, args.source, is_text=args.is_text)
    elif args.stage == 3:
        output = run_stage3(config, args.source, is_text=args.is_text)
    elif args.stage == 4:
        output = run_stage4(config, args.source, is_text=args.is_text)
    elif args.stage == 5:
        output = run_stage5(config, args.source, is_text=args.is_text)
    else:
        print(f"Stage {args.stage} not yet implemented")
        sys.exit(1)

    # Output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\nWritten to {out_path}")
    else:
        json.dump(output, sys.stdout, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()