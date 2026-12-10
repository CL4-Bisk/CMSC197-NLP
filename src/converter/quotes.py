"""Shared quote detection utilities for Pipeline 1 v2.

Single source of truth for quote pair handling, span finding, and masking.
Used by Stage 1 (narrator detection), Stage 2 (boundary detection), and Stage 3 (POV).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.converter.constants import ALL_QUOTE_PAIRS


@dataclass
class QuoteSpan:
    """A quoted span within a paragraph."""
    text: str                    # Content without quote marks
    quoted: bool                 # True = inside quotes
    start: int                   # Start offset in paragraph (incl. opening quote)
    end: int                     # End offset in paragraph (excl. closing quote)
    opener: str                  # Opening quote char
    closer: str                  # Closing quote char
    depth: int = 0               # Nesting depth (0 = top level)
    italic: bool = False         # Entire span is italic


def _is_apostrophe(text: str, idx: int) -> bool:
    """Check if character at idx is an apostrophe within a word (contraction/possessive)."""
    ch = text[idx]
    if ch not in ("'", "’"):
        return False
    prev_is_alnum = idx > 0 and text[idx - 1].isalnum()
    next_is_alnum = idx + 1 < len(text) and text[idx + 1].isalnum()
    return prev_is_alnum and next_is_alnum


def _find_quote_spans(
    paragraph: str,
    quote_pairs: dict[str, str] | None = None,
    carryover_stack: list[tuple[str, int]] | None = None,
    chapter_char_offset: int = 0,
) -> list[QuoteSpan] | tuple[list[QuoteSpan], list[tuple[str, int]]]:
    """
    Find all quoted spans in a paragraph, handling nesting and carryover.

    Args:
        paragraph: Text to process
        quote_pairs: Mapping of opening -> closing quote chars (defaults to ALL_QUOTE_PAIRS)
        carryover_stack: Unclosed quotes from previous paragraph
            (list of (closer, absolute_start_offset_in_chapter))
        chapter_char_offset: Absolute character offset of this paragraph start within the chapter

    Returns:
        If carryover_stack is None: list[QuoteSpan] (backward compatible)
        If carryover_stack is provided: (spans, new_carryover_stack)
    """
    if quote_pairs is None:
        quote_pairs = ALL_QUOTE_PAIRS

    spans: list[QuoteSpan] = []
    stack: list[tuple[str, int]] = list(carryover_stack) if carryover_stack else []
    i = 0
    n = len(paragraph)

    # Check if paragraph starts with a quote character (after whitespace)
    first_non_ws_idx = 0
    while first_non_ws_idx < n and paragraph[first_non_ws_idx].isspace():
        first_non_ws_idx += 1
    para_starts_with_quote_char = first_non_ws_idx < n and paragraph[first_non_ws_idx] in quote_pairs
    first_quote_char = paragraph[first_non_ws_idx] if para_starts_with_quote_char else None

    # Carryover resolution logic
    if stack and para_starts_with_quote_char:
        expected_closer = stack[-1][0]
        if first_quote_char == expected_closer:
            # Same-character quote continuation: "Hello / " world."
            # The quote at position 0 is a continuation marker, not a new quote.
            i = first_non_ws_idx + 1  # Skip the continuation quote character
        else:
            # Different quote character - could be nested quote or new quote
            pass
    elif stack and not para_starts_with_quote_char:
        # Carryover open but paragraph doesn't start with quote.
        # Convention: continued speech paragraphs MUST start with a quote mark.
        stack = []  # Drop carryover

    while i < n:
        ch = paragraph[i]
        abs_pos = chapter_char_offset + i

        # Skip apostrophes within words (contractions/possessives like don't, Subaru's)
        if _is_apostrophe(paragraph, i):
            i += 1
            continue

        if not stack and ch in quote_pairs:
            # Opening quote
            stack.append((quote_pairs[ch], abs_pos))
            i += 1
        elif stack and ch == stack[-1][0]:
            # Closing quote
            closer, abs_start = stack.pop()
            rel_start = abs_start - chapter_char_offset
            opener = paragraph[rel_start] if 0 <= rel_start < n else "?"
            quoted_text = paragraph[rel_start + 1:i] if rel_start >= 0 else paragraph[:i]
            spans.append(QuoteSpan(
                text=quoted_text,
                quoted=True,
                start=max(0, rel_start),
                end=i + 1,
                opener=opener,
                closer=closer,
                depth=len(stack) + 1,
            ))
            i += 1
        else:
            i += 1

    # Unclosed quotes carry forward to next paragraph (with absolute offsets)
    new_carryover: list[tuple[str, int]] = []
    for closer, abs_start in stack:
        rel_start = abs_start - chapter_char_offset
        if rel_start >= 0:
            # Opened in this paragraph
            opener = paragraph[rel_start]
            quoted_text = paragraph[rel_start + 1:]
            spans.append(QuoteSpan(
                text=quoted_text,
                quoted=True,
                start=rel_start,
                end=n,
                opener=opener,
                closer=closer,
                depth=len(stack),
            ))
        else:
            # Already carried from previous paragraph - continue carrying
            opener = "?"  # We don't have the original opener
            spans.append(QuoteSpan(
                text=paragraph,
                quoted=True,
                start=0,
                end=n,
                opener=opener,
                closer=closer,
                depth=len(stack),
            ))
        new_carryover.append((closer, abs_start))

    spans.sort(key=lambda s: s.start)
    if carryover_stack is None:
        return spans  # Backward compatible
    return spans, new_carryover


def _merge_overlapping_spans(spans: list[QuoteSpan], paragraph: str) -> list[QuoteSpan]:
    """Merge overlapping/nested spans, keeping outermost."""
    if not spans:
        return []
    merged = [spans[0]]
    for span in spans[1:]:
        last = merged[-1]
        if span.start <= last.end:
            merged[-1] = QuoteSpan(
                text=paragraph[last.start:span.end],
                quoted=True,
                start=last.start,
                end=max(last.end, span.end),
                opener=last.opener,
                closer=span.closer,
                depth=min(last.depth, span.depth),
            )
        else:
            merged.append(span)
    return merged


def _italic_mask(text: str) -> list[bool]:
    """Per-character italic mask from *...* markers."""
    n = len(text)
    italic = [False] * n
    stars = [i for i, ch in enumerate(text) if ch == "*"]
    if not stars or len(stars) % 2:
        return italic
    state = False
    for i, ch in enumerate(text):
        if ch == "*":
            state = not state
        else:
            italic[i] = state
    return italic


def _is_span_italic(text: str, italic_mask: list[bool], start: int, end: int) -> bool:
    """Check if span (excluding whitespace) is fully italic."""
    content_indices = [i for i in range(start, end) if i < len(italic_mask) and not text[i].isspace()]
    if not content_indices:
        return False
    return all(italic_mask[i] for i in content_indices)


def build_quote_mask(
    text: str,
    quote_pairs: dict[str, str] | None = None,
    *,
    per_paragraph: bool = False,
    paragraphs: list[str] | None = None,
) -> list[bool] | list[list[bool]]:
    """
    Build a per-character mask: True = inside quoted span.

    This is the function Stage 1 (and others) should use to mask out
    quoted text when computing narrator metrics.

    Args:
        text: Full text (concatenated paragraphs) or single paragraph
        quote_pairs: Quote pair mappings
        per_paragraph: If True, process each paragraph separately with carryover
        paragraphs: If per_paragraph=True, list of paragraph texts (for proper carryover)

    Returns:
        If per_paragraph=False: list[bool] for the full text
        If per_paragraph=True: list[list[bool]] - one mask per paragraph
    """
    if quote_pairs is None:
        quote_pairs = ALL_QUOTE_PAIRS

    if not per_paragraph or paragraphs is None:
        # Single text block (backward compatible)
        spans = _find_quote_spans(text, quote_pairs)
        mask = [False] * len(text)
        for span in spans:
            for i in range(span.start, min(span.end, len(mask))):
                mask[i] = True
        return mask

    # Per-paragraph processing with carryover_stack for multi-paragraph quotes
    masks: list[list[bool]] = []
    carryover_stack: list[tuple[str, int]] = []
    chapter_char_offset = 0

    for para_text in paragraphs:
        spans, carryover_stack = _find_quote_spans(
            para_text, quote_pairs, carryover_stack, chapter_char_offset
        )
        mask = [False] * len(para_text)
        for span in spans:
            for i in range(span.start, min(span.end, len(mask))):
                mask[i] = True
        masks.append(mask)
        chapter_char_offset += len(para_text) + 2  # +2 for "\n\n"

    return masks


def count_tokens_outside_quotes(text: str, quote_pairs: dict[str, str] | None = None) -> int:
    """Count approximate word tokens outside quoted spans."""
    if quote_pairs is None:
        quote_pairs = ALL_QUOTE_PAIRS
    # Split into paragraphs for proper multi-paragraph quote handling
    paragraphs = text.split("\n\n")
    masks = build_quote_mask(text, quote_pairs, per_paragraph=True, paragraphs=paragraphs)

    token_count = 0
    for para_text, mask in zip(paragraphs, masks):
        tokens = para_text.split()
        pos = 0
        for token in tokens:
            start = para_text.find(token, pos)
            if start == -1:
                continue
            end = start + len(token)
            is_quoted = any(mask[i] for i in range(start, min(end, len(mask))))
            if not is_quoted:
                token_count += 1
            pos = end
    return token_count


def count_first_person_outside_quotes(text: str, quote_pairs: dict[str, str] | None = None) -> int:
    """
    Count first-person pronoun tokens (I, me, my, mine, myself) outside quotes.

    Used for narrator detection token-rate metric.
    """
    if quote_pairs is None:
        quote_pairs = ALL_QUOTE_PAIRS
    # Split into paragraphs for proper multi-paragraph quote handling
    paragraphs = text.split("\n\n")
    masks = build_quote_mask(text, quote_pairs, per_paragraph=True, paragraphs=paragraphs)

    import re
    pattern = re.compile(r'\b(I|me|my|mine|myself|I\'m|I\'d|I\'ll|I\'ve)\b', re.IGNORECASE)
    count = 0
    for para_text, mask in zip(paragraphs, masks):
        for match in pattern.finditer(para_text):
            start, end = match.span()
            if not any(mask[i] for i in range(start, min(end, len(mask)))):
                count += 1
    return count


def count_i_speech_tags_outside_quotes(text: str, quote_pairs: dict[str, str] | None = None) -> int:
    """
    Count 'I + speech verb' patterns outside quotes.

    Used for narrator detection tag-count signal.
    """
    if quote_pairs is None:
        quote_pairs = ALL_QUOTE_PAIRS
    # Split into paragraphs for proper multi-paragraph quote handling
    paragraphs = text.split("\n\n")
    masks = build_quote_mask(text, quote_pairs, per_paragraph=True, paragraphs=paragraphs)

    import re
    from src.converter.constants import make_attribution_regex, build_verb_config

    verb_regex = make_attribution_regex(build_verb_config())
    pattern = re.compile(rf'\bI\s+(?:{verb_regex})\b', re.IGNORECASE)

    count = 0
    for para_text, mask in zip(paragraphs, masks):
        for match in pattern.finditer(para_text):
            start, end = match.span()
            if not any(mask[i] for i in range(start, min(end, len(mask)))):
                count += 1
    return count