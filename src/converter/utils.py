"""Utility functions for Pipeline 1."""
from src.schema import DEFAULT_DIALOGUE_BOX_LIMIT, ScriptLine, LineType


def split_long_dialogue_lines(
    lines: list[ScriptLine],
    max_chars: int = DEFAULT_DIALOGUE_BOX_LIMIT,
) -> list[ScriptLine]:
    """
    Split dialogue/monologue lines that exceed max_chars into multiple lines.

    Preserves speaker, emotions, and source_ref on the first segment;
    subsequent segments get continuation IDs.
    """
    result = []
    for line in lines:
        if line.type == LineType.NARRATION or len(line.text) <= max_chars:
            result.append(line)
            continue

        # Split into chunks
        words = line.text.split()
        chunks = []
        current = []
        current_len = 0

        for word in words:
            word_len = len(word) + (1 if current else 0)  # +1 for space
            if current_len + word_len > max_chars and current:
                chunks.append(" ".join(current))
                current = [word]
                current_len = len(word)
            else:
                current.append(word)
                current_len += word_len

        if current:
            chunks.append(" ".join(current))

        # Create new lines for each chunk
        for i, chunk in enumerate(chunks):
            new_id = f"{line.id}_part{i+1}" if i > 0 else line.id
            result.append(ScriptLine(
                id=new_id,
                text=chunk,
                type=line.type,
                speaker=line.speaker,
                emotions=line.emotions if i == 0 else [],  # emotions on first part
                source_ref=line.source_ref,
            ))

    return result


def validate_dialogue_box_limits(
    lines: list[ScriptLine],
    max_chars: int = DEFAULT_DIALOGUE_BOX_LIMIT,
) -> list[tuple[ScriptLine, str]]:
    """
    Check all lines for dialogue box limit violations.

    Returns list of (line, warning_message) for lines that exceed limit.
    """
    violations = []
    for line in lines:
        if line.type != LineType.NARRATION and len(line.text) > max_chars:
            violations.append((
                line,
                f"Line {line.id} ({line.type.value}) exceeds dialogue box limit: "
                f"{len(line.text)} chars > {max_chars} "
                f"({line.dialogue_box_count} boxes needed)"
            ))
    return violations