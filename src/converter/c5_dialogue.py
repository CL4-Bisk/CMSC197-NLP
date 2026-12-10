"""Pipeline 1 v2, Stage 5: Dialogue Normalization (Corpus E).

D1 (Rule-based):
- Classify each line as narration, spoken, or thought
- Strip attribution tags and merge split quotes (group_id + adjacent same-speaker)
- Keep removed tag in stripped_tag

D2 (LLM - stubbed):
- Rewrite reported speech as direct speech
- Convert narrated thoughts to thought lines
- Set rewritten=true and keep original in raw_text
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from src.converter.config import DialogueConfig
from src.converter.models import (
    AttributedLine,
    DialogueLine,
    RawLine,
)

# Punctuation that marks a complete thought (including interrupted thoughts)
THOUGHT_END_PUNCT = (".", "!", "?", "…", "—", "–")


def _clean_italic_text(text: str) -> str:
    """Strip markdown italic markers from text."""
    return text.strip().strip("*_")


def _ends_with_thought_punct(text: str) -> bool:
    """Check if cleaned text ends with thought-terminating punctuation."""
    clean = _clean_italic_text(text).rstrip()
    return clean.endswith(THOUGHT_END_PUNCT)


def _is_thought_line(raw: RawLine, config: DialogueConfig) -> bool:
    """Determine if an italic line is a thought vs. emphasis."""
    if not raw.italic or raw.quoted:
        return False
    clean = _clean_italic_text(raw.text)
    words = clean.split()
    if len(words) >= config.thought_min_words:
        return True
    if _ends_with_thought_punct(raw.text):
        return True
    return False


def classify_line(
    attributed: AttributedLine,
    config: DialogueConfig = DialogueConfig(),
) -> tuple[str, bool]:
    """
    Classify a single attributed line.

    Returns:
        (kind, is_thought) where kind is "narration" | "spoken" | "thought"
    """
    raw = attributed.cued_line.raw_line

    # Scare quotes always narration (even if Stage 4 erroneously assigned speaker)
    if raw.scare_quote:
        return "narration", False

    # Full-line italic: thought if it passes the thought heuristic
    if raw.italic and not raw.quoted:
        if _is_thought_line(raw, config):
            return "thought", True
        return "narration", False

    # Speaker attributed → spoken
    if attributed.speaker_id is not None:
        return "spoken", False

    # Quoted but no speaker → untagged dialogue
    if raw.quoted:
        return "spoken", False

    return "narration", False


def _split_on_scene_breaks(
    group_pairs: list[tuple[int, AttributedLine]],
) -> list[list[tuple[int, AttributedLine]]]:
    """Split a group into contiguous sub-groups at scene breaks."""
    if not group_pairs:
        return []

    sub_groups = []
    current = [group_pairs[0]]

    for abs_idx, line in group_pairs[1:]:
        if line.cued_line.raw_line.scene_break_before:
            sub_groups.append(current)
            current = [(abs_idx, line)]
        else:
            current.append((abs_idx, line))

    sub_groups.append(current)
    return sub_groups


def _merge_subgroup(
    subgroup: list[tuple[int, AttributedLine]],
    attributed: list[AttributedLine],
    config: DialogueConfig,
) -> list[DialogueLine]:
    """Merge a single contiguous sub-group (no scene breaks inside)."""
    if not subgroup:
        return []

    # Collect absolute tag indices from ALL lines in this sub-group
    tag_indices = {
        line.cued_line.raw_line.tag_of
        for _, line in subgroup
        if line.cued_line.raw_line.tag_of is not None
        and 0 <= line.cued_line.raw_line.tag_of < len(attributed)
    }

    # Dialogue lines = those whose abs_idx NOT in tag_indices
    dialogue_pairs = [(i, line) for i, line in subgroup if i not in tag_indices]

    if not dialogue_pairs:
        # Edge case: group only contains tag line(s) — return empty
        consumed = {i for i, _ in subgroup}
        return [], consumed

    # Sort by absolute index to preserve order
    dialogue_pairs.sort(key=lambda x: x[0])
    tag_indices_sorted = sorted(tag_indices)

    # Build merged text (concatenate dialogue fragments)
    merged_text = " ".join(line.cued_line.raw_line.text for _, line in dialogue_pairs)

    # Build stripped_tag from all tag lines
    stripped_tag = " ".join(
        attributed[idx].cued_line.raw_line.text for idx in tag_indices_sorted
    )

    # Classify using the FIRST dialogue line (they share same quote/italic state)
    first_line = dialogue_pairs[0][1]
    kind, is_thought = classify_line(first_line, config)

    # Create merged DialogueLine
    # Use the first dialogue line's attributed_line as base
    base_attr = first_line
    merged = DialogueLine(
        attributed_line=base_attr,
        kind=kind,
        is_thought=is_thought,
        raw_text=merged_text,
        stripped_tag=stripped_tag if stripped_tag else None,
        rewritten=False,
    )

    # Mark all consumed indices
    consumed = {i for i, _ in subgroup}

    return [merged], consumed


def merge_split_quotes(
    attributed: list[AttributedLine],
    config: DialogueConfig,
) -> list[DialogueLine]:
    """
    Pass 1: Merge lines sharing group_id (split quotes with attribution tags).
    Handles scene breaks within groups by splitting into sub-groups.
    """
    # Group by group_id, keeping absolute indices
    groups: dict[int, list[tuple[int, AttributedLine]]] = defaultdict(list)
    for abs_idx, attr_line in enumerate(attributed):
        gid = attr_line.cued_line.raw_line.group_id
        if gid is not None:
            groups[gid].append((abs_idx, attr_line))

    result: list[DialogueLine] = []
    seen_indices: set[int] = set()

    # Process groups in order of first appearance
    for abs_idx, attr_line in enumerate(attributed):
        if abs_idx in seen_indices:
            continue

        gid = attr_line.cued_line.raw_line.group_id
        if gid is not None and gid in groups:
            # Process this group (with scene-break splitting)
            group_pairs = groups[gid]
            sub_groups = _split_on_scene_breaks(group_pairs)

            for sub in sub_groups:
                merged_lines, consumed = _merge_subgroup(sub, attributed, config)
                result.extend(merged_lines)
                seen_indices.update(consumed)
        else:
            # Ungrouped line — will be handled in second pass
            pass

    return result, seen_indices


def _wrap_ungrouped(
    attributed: list[AttributedLine],
    seen_indices: set[int],
    config: DialogueConfig,
) -> list[DialogueLine]:
    """Convert ungrouped attributed lines to DialogueLine."""
    result: list[DialogueLine] = []
    for i, attr_line in enumerate(attributed):
        if i in seen_indices:
            continue
        kind, is_thought = classify_line(attr_line, config)
        result.append(DialogueLine(
            attributed_line=attr_line,
            kind=kind,
            is_thought=is_thought,
            raw_text=attr_line.cued_line.raw_line.text,
            stripped_tag=None,
            rewritten=False,
        ))
    return result


def _has_scene_break_between(
    attributed: list[AttributedLine],
    start_idx: int,
    end_idx: int,
) -> bool:
    """Check if any attributed line between start_idx (exclusive) and end_idx (inclusive) has scene_break_before."""
    for k in range(start_idx + 1, end_idx + 1):
        if k < len(attributed) and attributed[k].cued_line.raw_line.scene_break_before:
            return True
    return False


def merge_adjacent_same_speaker(
    lines: list[DialogueLine],
    attributed: list[AttributedLine],
    config: DialogueConfig,
) -> list[DialogueLine]:
    """
    Pass 2: Merge adjacent DialogueLines with same speaker that are both quoted speech.
    Only merges if both are kind="spoken" AND raw.quoted=True (prevents merging narration).
    Also respects scene breaks between the original attributed lines.
    """
    if not config.merge_adjacent_same_speaker or len(lines) < 2:
        return lines

    # Build a map from AttributedLine identity to its index in the attributed list
    attr_to_idx = {id(al): i for i, al in enumerate(attributed)}

    result: list[DialogueLine] = []
    i = 0
    while i < len(lines):
        current = lines[i]
        # Look ahead for mergeable lines
        if (current.kind == "spoken" and
            current.attributed_line.cued_line.raw_line.quoted and
            current.attributed_line.speaker_id is not None):

            merged_text = current.raw_text
            merged_stripped_tag = current.stripped_tag
            j = i + 1

            while j < len(lines):
                next_line = lines[j]
                # Check merge conditions
                if (next_line.kind == "spoken" and
                    next_line.attributed_line.cued_line.raw_line.quoted and
                    current.attributed_line.speaker_method == "tag" and
                    next_line.attributed_line.speaker_method == "tag" and
                    next_line.attributed_line.speaker_id == current.attributed_line.speaker_id):

                    # Check for scene break between the attributed lines
                    curr_idx = attr_to_idx.get(id(current.attributed_line))
                    next_idx = attr_to_idx.get(id(next_line.attributed_line))
                    if curr_idx is not None and next_idx is not None:
                        current_raw = current.attributed_line.cued_line.raw_line
                        next_raw = next_line.attributed_line.cued_line.raw_line
                        if (
                            current_raw.chapter != next_raw.chapter
                            or current_raw.paragraph != next_raw.paragraph
                        ):
                            break
                        if _has_scene_break_between(attributed, curr_idx, next_idx):
                            break

                    # Merge
                    merged_text += " " + next_line.raw_text
                    if next_line.stripped_tag:
                        merged_stripped_tag = (
                            (merged_stripped_tag + " " + next_line.stripped_tag)
                            if merged_stripped_tag else next_line.stripped_tag
                        )
                    j += 1
                else:
                    break

            if j > i + 1:
                # Create merged line
                merged = replace(current,
                    raw_text=merged_text,
                    stripped_tag=merged_stripped_tag)
                result.append(merged)
                i = j
            else:
                result.append(current)
                i += 1
        else:
            result.append(current)
            i += 1

    return result


def rewrite_dialogue(
    lines: list[DialogueLine],
    config: DialogueConfig,
) -> list[DialogueLine]:
    """
    D2: LLM rewriting (stub).

    Future: Convert reported speech → direct speech, narrated thoughts → thought lines.
    For now, returns lines unchanged with rewritten=False.
    """
    if not config.llm_fallback:
        return lines

    # TODO: Implement LLM call here
    # For each line:
    #   if kind == "spoken" and looks_like_reported_speech:
    #       rewritten = llm_convert_to_direct(line.raw_text)
    #   elif kind == "narration" and looks_like_narrated_thought:
    #       rewritten = llm_convert_to_thought(line.raw_text)
    #   line = replace(line, raw_text=rewritten, rewritten=True, kind=new_kind)

    import warnings
    warnings.warn(
        "DialogueConfig.llm_fallback=True but LLM rewriting not implemented; returning unchanged",
        stacklevel=2,
    )
    return lines


def normalize_dialogue(
    attributed: list[AttributedLine],
    config: DialogueConfig | None = None,
) -> list[DialogueLine]:
    """
    Main entry point for Stage 5 (D1 + D2).

    Args:
        attributed: Corpus D lines from Stage 4
        config: DialogueConfig (uses defaults if None)

    Returns:
        Corpus E: list[DialogueLine]
    """
    config = config or DialogueConfig()

    # Pass 1: Merge split quotes by group_id
    merged_lines, seen_indices = merge_split_quotes(attributed, config)

    # Pass 1b: Wrap ungrouped lines
    ungrouped = _wrap_ungrouped(attributed, seen_indices, config)
    all_lines = merged_lines + ungrouped

    # Sort by original position (first attributed_line index)
    attributed_positions = {
        id(line): index
        for index, line in enumerate(attributed)
    }
    all_lines.sort(key=lambda d: attributed_positions[id(d.attributed_line)])

    # Pass 2: Merge adjacent same-speaker quoted lines
    all_lines = merge_adjacent_same_speaker(all_lines, attributed, config)

    reconstructed_lines = []
    for current in all_lines:
        if current.kind != "narration" or not current.raw_text.lstrip().startswith(","):
            reconstructed_lines.append(current)
            continue
        if not reconstructed_lines:
            reconstructed_lines.append(current)
            continue

        previous = reconstructed_lines[-1]
        previous_raw = previous.attributed_line.cued_line.raw_line
        current_raw = current.attributed_line.cued_line.raw_line
        if (previous_raw.chapter, previous_raw.paragraph) != (
            current_raw.chapter,
            current_raw.paragraph,
        ):
            reconstructed_lines.append(current)
        elif previous.kind == "narration":
            reconstructed_lines[-1] = replace(
                previous,
                raw_text=f"{previous.raw_text.rstrip()}{current.raw_text.lstrip()}",
            )
        elif previous.kind in {"spoken", "thought"} and previous.stripped_tag:
            reconstructed_lines.append(
                replace(
                    current,
                    raw_text=f"{previous.stripped_tag.rstrip()}{current.raw_text.lstrip()}",
                )
            )
        else:
            reconstructed_lines.append(current)

    all_lines = reconstructed_lines
    all_lines = [
        line
        for line in all_lines
        if line.kind != "narration"
        or any(character.isalnum() for character in line.raw_text)
    ]

    # D2: LLM rewriting (stub)
    all_lines = rewrite_dialogue(all_lines, config)

    return all_lines


def attributed_to_dialogue(
    attributed: list[AttributedLine],
    config: DialogueConfig | None = None,
) -> list[DialogueLine]:
    """Convenience function matching Stage 4's cues_to_attributed pattern."""
    return normalize_dialogue(attributed, config)


if __name__ == "__main__":
    import sys

    from src.converter.c0_preprocess import preprocess
    from src.converter.c1_inventory import build_inventory
    from src.converter.c2_boundary import split_boundary
    from src.converter.c3_cues import annotate_cues
    from src.converter.c4_speakers import cues_to_attributed
    from src.converter.config import load_config

    text = sys.argv[1] if len(sys.argv) > 1 else (
        "Chapter 1\n\n"
        'Lin Feng stood in the courtyard. "I will win," he said.\n\n'
        'The elder nodded. "Good."\n\n'
        'Young Master Lin smiled. "You have spirit."\n\n'
        '***\n\n'
        'Chapter 2\n\n'
        '"Who goes there?" a guard asked.\n\n'
        '"Just a traveler," Lin replied.\n\n'
        '*I must win,* he thought.\n\n'
        'He *really* hated losing.\n\n'
        'She called it a "necessary evil" and left.'
    )

    cfg = load_config("configs/pipeline1.yaml")
    prep = preprocess(text, cfg.preprocess, is_text=True)
    inv = build_inventory(prep, cfg.characters)
    beats = split_boundary(prep, cfg.boundary)
    cues = annotate_cues(beats, inv, cfg.cues)
    attributed = cues_to_attributed(cues, inv, cfg.speaker)
    dialogue = attributed_to_dialogue(attributed, cfg.dialogue)

    print(f"Dialogue lines (Corpus E): {len(dialogue)}")
    for i, dl in enumerate(dialogue):
        speaker = dl.attributed_line.speaker_id
        speaker_name = "N/A"
        if speaker:
            for c in inv.characters:
                if c.id == speaker:
                    speaker_name = c.canonical_name
                    break
        tag = f" [{dl.stripped_tag}]" if dl.stripped_tag else ""
        print(f"  {i}: [{dl.kind}] {speaker_name}: {dl.raw_text[:80]}{tag}")
