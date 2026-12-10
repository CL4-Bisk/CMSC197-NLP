"""Pipeline 1 v2: Main Pipeline Runner.

Orchestrates stages 0-8 and returns the final VNScript with a run report.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from src.converter.c0_preprocess import preprocess, PreprocessResult
from src.converter.c1_inventory import build_inventory, CharacterInventory
from src.converter.c2_boundary import split_boundary, BoundaryConfig
from src.converter.c3_cues import annotate_cues, CuesConfig, release_embedding_model
from src.converter.c4_speakers import assign_speakers, SpeakerConfig
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.c6_emotions import run_emotions
from src.converter.c7_segment import segment_scenarios, SegmentResult
from src.converter.c8_export import build_vnscript, RunReport
from src.converter.config import PipelineConfig
from src.converter.model_manager import release_all_models
from src.converter.models import (
    AttributedLine,
    DialogueLine,
    RawLine,
    CuedLine,
    Scenario,
    Event,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Stage Runners (return data objects, not serialized dicts)
# --------------------------------------------------------------------------- #

def run_stage0(config: PipelineConfig, source: str, is_text: bool = False) -> PreprocessResult:
    """Run Stage 0: Preprocessing."""
    logger.info(f"Loading: {source}")
    prep_result = preprocess(source, config.preprocess, is_text=is_text)

    logger.info(f"Chapters: {len(prep_result.chapters)}")
    total_paras = sum(len(c.paragraphs) for c in prep_result.chapters)
    logger.info(f"Paragraphs: {total_paras}")
    logger.info(f"Drop log entries: {len(prep_result.drop_log)}")

    for c in prep_result.chapters:
        logger.info(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")

    return prep_result


def run_stage1(config: PipelineConfig, prep_result: PreprocessResult) -> CharacterInventory:
    """Run Stage 1: Character Inventory."""
    inventory = build_inventory(prep_result, config.characters)

    logger.info(f"\nCharacters found: {len(inventory.characters)}")
    for c in inventory.characters:
        logger.info(f"  {c.canonical_name} ({c.kind}): {c.mention_count()} mentions, aliases={c.aliases[:5]}")

    if inventory.narrator_id:
        narrator = next((c for c in inventory.characters if c.id == inventory.narrator_id), None)
        if narrator:
            logger.info(f"Narrator: {narrator.canonical_name}")
    else:
        logger.info("Narrator: None")

    logger.info(f"Registry entries: {len(inventory.registry)}")
    logger.info(f"Mention index entries: {len(inventory.mention_index)}")

    # Release models after Stage 1 (spaCy NER, fastcoref)
    release_all_models()

    return inventory


def run_stage2(config: PipelineConfig, prep_result: PreprocessResult) -> list[RawLine]:
    """Run Stage 2: Boundary Detection."""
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

    logger.info(f"\nLines (Corpus B): {len(beats)}")
    logger.info(f"  Dialogue: {len(quoted)}")
    logger.info(f"  Scare quotes: {len(scare)}")
    logger.info(f"  Thoughts (italic): {len(italic)}")
    logger.info(f"  Narration: {len(narration)}")
    logger.info(f"  Grouped (quote+attr): {len(grouped)}")
    logger.info(f"  Scene breaks: {len(scene_breaks)}")

    return beats


def run_stage3(config: PipelineConfig, beats: list[RawLine], inventory: CharacterInventory) -> list[CuedLine]:
    """Run Stage 3: Cue Annotation."""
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

    logger.info(f"\nCued Lines (Corpus C): {len(cues)}")
    logger.info(f"  Lines with mentions: {len(mention_lines)}")
    logger.info(f"  Lines with location cue: {len(loc_lines)}")
    logger.info(f"  Lines with time cue: {len(time_lines)}")
    logger.info(f"  Lines with POV: {len(pov_lines)}")

    # Release embedding model after Stage 3 (sentence-transformers)
    release_embedding_model()

    return cues


def run_stage4(config: PipelineConfig, cues: list[CuedLine], inventory: CharacterInventory) -> list[AttributedLine]:
    """Run Stage 4: Speaker Attribution."""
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

    logger.info(f"\nAttributed Lines (Corpus D): {len(attributed)}")
    logger.info(f"  Dialogue lines with speaker: {len(dialogue_lines)}")
    logger.info(f"  Attribution methods: {methods}")

    return attributed


def run_stage5(config: PipelineConfig, attributed: list[AttributedLine]) -> list[DialogueLine]:
    """Run Stage 5: Dialogue Normalization."""
    dialogue = attributed_to_dialogue(attributed, config.dialogue)

    # Stats for dialogue
    kind_counts = {}
    for dl in dialogue:
        kind_counts[dl.kind] = kind_counts.get(dl.kind, 0) + 1
    rewritten_count = sum(1 for dl in dialogue if dl.rewritten)
    merged_count = sum(1 for dl in dialogue if dl.stripped_tag)

    logger.info(f"\nDialogue Lines (Corpus E): {len(dialogue)}")
    logger.info(f"  Kind distribution: {kind_counts}")
    logger.info(f"  Lines with stripped tags: {merged_count}")
    logger.info(f"  Rewritten lines (D2): {rewritten_count}")

    return dialogue


def run_stage6(config: PipelineConfig, dialogue: list[DialogueLine]) -> list[DialogueLine]:
    """Run Stage 6: Emotion Annotation."""
    dialogue = run_emotions(dialogue, config.emotions)

    # Stats for emotions
    emotion_counts = {}
    lines_with_emotions = 0
    for dl in dialogue:
        if getattr(dl, "emotions", None):
            lines_with_emotions += 1
            for e in dl.emotions:
                emotion_counts[e["label"]] = emotion_counts.get(e["label"], 0) + 1

    logger.info(f"\nEmotion Annotation (Corpus F): {lines_with_emotions} lines annotated")
    logger.info(f"  Emotion distribution: {emotion_counts}")

    # Release emotion model after Stage 6 (distilroberta/GoEmotions)
    release_all_models()

    return dialogue


def run_stage7(config: PipelineConfig, dialogue: list[DialogueLine]) -> SegmentResult:
    """Run Stage 7: Scenario/Event Segmentation."""
    result = segment_scenarios(dialogue, config.segment)

    logger.info(f"\nScenario Segmentation (Stage 7): {len(result.scenarios)} scenarios, {len(result.events)} events")
    for sc in result.scenarios:
        time_str = sc.time_cue.value if sc.time_cue else "N/A"
        loc_str = sc.loc_cue or "N/A"
        pov_str = sc.pov_character or "N/A"
        logger.info(f"  {sc.id}: {sc.name} (lines {sc.line_start}-{sc.line_end}, ch{sc.chapter}, time={time_str}, loc={loc_str}, POV={pov_str})")
    for evt in result.events:
        logger.info(f"  {evt.id}: {evt.name} (scenarios: {evt.scenario_ids}, ch{evt.chapter_range[0]}-{evt.chapter_range[1]})")

    # Release embedding model after Stage 7 (sentence-transformers)
    release_all_models()

    return result


def run_stage8(
    config: PipelineConfig,
    dialogue: list[DialogueLine],
    inventory: CharacterInventory,
    segment_result: SegmentResult,
    prep_result: PreprocessResult,
    generated_at: Optional[Any] = None,
) -> tuple[Any, RunReport]:
    """Run Stage 8: VNScript Export."""
    # Collect model usage for meta
    model_usage = {}
    if config.characters.ner_model != "none":
        model_usage["stage1"] = config.characters.ner_model
    if config.characters.coref_model != "none":
        model_usage["stage1_coref"] = config.characters.coref_model
    if config.cues.setting.method == "embedding" or config.cues.setting.method == "hybrid":
        model_usage["stage3"] = config.cues.setting.embedding_model if hasattr(config.cues.setting, 'embedding_model') else "sentence-transformers"
    if config.segment.use_embeddings:
        model_usage["stage7"] = config.segment.embedding_model
    if config.emotions.model != "nrc":
        model_usage["stage6"] = config.emotions.model

    vnscript, report = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inventory,
        segment_result=segment_result,
        prep_result=prep_result,
        config=config,
        generated_at=generated_at,
        model_usage=model_usage,
    )

    logger.info(f"\nVNScript Export (Stage 8): {report.characters} chars, {report.events} events, {report.scenarios} scenarios, {sum(report.lines_by_type.values())} lines")

    return vnscript, report


# --------------------------------------------------------------------------- #
# Pipeline Runner
# --------------------------------------------------------------------------- #

# Type alias for stage runner: (config, *prev_results) -> result
StageRunner = Callable[..., Any]

STAGE_RUNNERS: dict[int, tuple[StageRunner, list[str]]] = {
    0: (run_stage0, ["config", "source", "is_text"]),
    1: (run_stage1, ["config", "prep_result"]),
    2: (run_stage2, ["config", "prep_result"]),
    3: (run_stage3, ["config", "beats", "inventory"]),
    4: (run_stage4, ["config", "cues", "inventory"]),
    5: (run_stage5, ["config", "attributed"]),
    6: (run_stage6, ["config", "dialogue"]),
    7: (run_stage7, ["config", "dialogue"]),
    8: (run_stage8, ["config", "dialogue", "inventory", "segment_result", "prep_result", "generated_at"]),
}

# Which previous results each stage needs (for building output)
STAGE_OUTPUT_ARGS: dict[int, list[str]] = {
    0: ["prep_result"],
    1: ["prep_result", "inventory"],
    2: ["prep_result", "inventory", "beats"],
    3: ["prep_result", "inventory", "cues"],
    4: ["prep_result", "inventory", "attributed"],
    5: ["prep_result", "inventory", "dialogue"],
    6: ["prep_result", "inventory", "dialogue"],
    7: ["prep_result", "inventory", "dialogue", "segment_result"],
    8: ["prep_result", "inventory", "dialogue", "segment_result", "vnscript", "report"],
}


def run_pipeline(
    config: PipelineConfig,
    source: str,
    target_stage: int,
    is_text: bool = False,
    generated_at: Optional[Any] = None,
) -> dict:
    """Run pipeline up to target_stage, returning final output.

    For stages 0-7, returns a dict with serialized intermediate output.
    For stage 8, returns a dict with 'vnscript' (VNScript) and 'report' (RunReport).
    """
    pipeline_start = time.perf_counter()
    # Results from each stage, keyed by stage name
    results: dict[str, Any] = {"config": config, "source": source, "is_text": is_text, "generated_at": generated_at}

    # Run stages sequentially up to target_stage
    for stage in range(target_stage + 1):
        runner, arg_names = STAGE_RUNNERS[stage]
        # Gather arguments from previous results
        args = [results[name] for name in arg_names]
        result = runner(*args)
        # Store result with appropriate key
        if stage == 0:
            results["prep_result"] = result
        elif stage == 1:
            results["inventory"] = result
        elif stage == 2:
            results["beats"] = result
        elif stage == 3:
            results["cues"] = result
        elif stage == 4:
            results["attributed"] = result
        elif stage == 5:
            results["dialogue"] = result
        elif stage == 6:
            results["dialogue"] = result
        elif stage == 7:
            results["segment_result"] = result
        elif stage == 8:
            results["vnscript"] = result[0]
            results["report"] = result[1]

    if target_stage == 8:
        results["report"].wall_time_seconds = time.perf_counter() - pipeline_start

    # Build output using the required arguments for this stage
    output_args = {name: results[name] for name in STAGE_OUTPUT_ARGS[target_stage]}
    return build_output(target_stage, **output_args)


def build_output(
    stage: int,
    prep_result: PreprocessResult,
    inventory: CharacterInventory | None = None,
    beats: list[RawLine] | None = None,
    cues: list[CuedLine] | None = None,
    attributed: list[AttributedLine] | None = None,
    dialogue: list[DialogueLine] | None = None,
    segment_result: SegmentResult | None = None,
    vnscript: Any = None,
    report: RunReport | None = None,
) -> dict:
    """Build output dict for a given stage."""
    base = {
        "stage": stage,
        "chapters": _serialize_chapters(prep_result.chapters),
        "drop_log": _serialize_drop_log(prep_result.drop_log),
    }

    if stage >= 1 and inventory is not None:
        base.update(_serialize_inventory(inventory))

    if stage >= 2 and beats is not None:
        base["lines"] = _serialize_lines(beats)

    if stage >= 3 and cues is not None:
        base["lines"] = _serialize_cued_lines(cues)

    if stage >= 4 and attributed is not None:
        base["lines"] = _serialize_attributed_lines(attributed)

    if stage >= 5 and dialogue is not None:
        base["lines"] = _serialize_dialogue_lines(dialogue)

    if stage >= 6 and dialogue is not None:
        base["lines"] = _serialize_dialogue_lines(dialogue)

    if stage >= 7 and segment_result is not None:
        base["scenarios"] = _serialize_scenarios(segment_result.scenarios)
        base["events"] = _serialize_events(segment_result.events)
        base["line_to_scenario"] = segment_result.line_to_scenario

    if stage == 8 and vnscript is not None:
        base["vnscript"] = vnscript.model_dump(mode="json")
        if report is not None:
            base["report"] = report.to_dict()

    return base


# --------------------------------------------------------------------------- #
# Serialization (for stages 0-7 debug output)
# --------------------------------------------------------------------------- #

def _serialize_chapters(chapters) -> list[dict]:
    return [
        {
            "index": c.index,
            "title": c.title,
            "paragraphs": [
                {"index": p.index, "text": p.text, "scene_break_before": p.scene_break_before}
                for p in c.paragraphs
            ],
        }
        for c in chapters
    ]


def _serialize_drop_log(drop_log) -> list[dict]:
    return [
        {
            "chapter": d.chapter,
            "paragraph": d.paragraph,
            "reason": d.reason,
            "text_preview": d.text_preview,
            "pattern_matched": d.pattern_matched,
        }
        for d in drop_log
    ]


def _serialize_inventory(inventory: CharacterInventory) -> dict:
    return {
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
                "is_narrator": c.is_narrator,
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


def _serialize_lines(lines: list[RawLine]) -> list[dict]:
    return [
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
        for i, b in enumerate(lines)
    ]


def _serialize_cued_lines(lines: list[CuedLine]) -> list[dict]:
    return [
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
        for i, cl in enumerate(lines)
    ]


def _serialize_attributed_lines(lines: list[AttributedLine]) -> list[dict]:
    return [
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
        for i, al in enumerate(lines)
    ]


def _serialize_dialogue_lines(lines: list[DialogueLine]) -> list[dict]:
    return [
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
            "emotions": getattr(dl, "emotions", None),
        }
        for i, dl in enumerate(lines)
    ]


def _serialize_scenarios(scenarios: list[Scenario]) -> list[dict]:
    return [
        {
            "id": sc.id,
            "name": sc.name,
            "line_start": sc.line_start,
            "line_end": sc.line_end,
            "chapter": sc.chapter,
            "paragraphs": list(sc.paragraphs),
            "time_cue": sc.time_cue.value if sc.time_cue else None,
            "loc_cue": sc.loc_cue,
            "pov_character": sc.pov_character,
            "characters_present": sorted(sc.characters_present),
            "summary": sc.summary,
        }
        for sc in scenarios
    ]


def _serialize_events(events: list[Event]) -> list[dict]:
    return [
        {
            "id": evt.id,
            "name": evt.name,
            "scenario_ids": evt.scenario_ids,
            "chapter_range": list(evt.chapter_range),
            "description": evt.description,
        }
        for evt in events
    ]