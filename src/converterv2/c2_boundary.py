"""Pipeline 1 v2, Stage 2: Line Splitting / Boundary Detection (Corpus B).

Splits paragraphs at quote boundaries, then by sentence.
Groups quotes with attribution tags (group_id, tag_of).
Flags scare quotes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from src.converterv2.config import BoundaryConfig
from src.converterv2.constants import (
    AttributionVerbConfig,
    build_verb_config,
    make_attribution_regex,
    is_attribution_context,
)
from src.converterv2.models import Chapter, Paragraph, PreprocessResult, RawLine

# --------------------------------------------------------------------------- #
# Internal data structures
# --------------------------------------------------------------------------- #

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


@dataclass
class TagSpan:
    """An attribution tag span."""
    text: str
    start: int
    end: int
    verb: str                    # The matched attribution verb
    is_pre: bool = False         # True if before quote, False if after
    is_internal: bool = False    # True if between two quotes


@dataclass
class _LineFragment:
    """Intermediate fragment before final RawLine assembly."""
    text: str
    quoted: bool
    italic: bool
    char_start: int
    char_end: int
    scare_quote: bool = False
    scene_break_before: bool = False
    group_id: Optional[int] = None
    tag_of: Optional[int] = None
    is_attribution: bool = False
    chapter: int = 0
    paragraph: int = 0


# --------------------------------------------------------------------------- #
# Sentence Splitter (lazy load)
# --------------------------------------------------------------------------- #

_sentence_splitter = None
_sentence_splitter_type = None


def _get_sentence_splitter(splitter_type: Literal["spacy", "pysbd"] = "spacy"):
    """Get or create sentence splitter."""
    global _sentence_splitter, _sentence_splitter_type
    if _sentence_splitter is not None and _sentence_splitter_type == splitter_type:
        return _sentence_splitter

    if splitter_type == "spacy":
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "parser", "lemmatizer"])
            nlp.add_pipe("sentencizer")
        except OSError:
            # Fallback to blank model with sentencizer
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
        _sentence_splitter = nlp
    else:
        try:
            import pysbd
            _sentence_splitter = pysbd.Segmenter(language="en", clean=False)
        except ImportError:
            raise ImportError("pySBD not installed. Run: pip install pysbd")

    _sentence_splitter_type = splitter_type
    return _sentence_splitter


import re

# Regex to protect hyphenated words during sentence splitting
_HYPHENATED_WORD_RE = re.compile(r'\b\w+(?:-\w+)+\b')

def _protect_hyphens(text: str) -> tuple[str, dict[str, str]]:
    """Replace hyphenated words with placeholders. Returns (protected_text, placeholder_map)."""
    placeholder_map = {}
    protected = text
    for i, match in enumerate(_HYPHENATED_WORD_RE.finditer(text)):
        placeholder = f"__HYPH_{i}__"
        placeholder_map[placeholder] = match.group(0)
        # Replace just the hyphens with a non-splitting character
        word = match.group(0)
        protected_word = word.replace("-", "‑")  # Non-breaking hyphen
        protected = protected.replace(word, protected_word, 1)
    return protected, placeholder_map

def _restore_hyphens(text: str, placeholder_map: dict[str, str]) -> str:
    """Restore hyphens from placeholders (not needed with non-breaking hyphen approach)."""
    # Non-breaking hyphens are already in place, just return
    return text

def _split_sentences(text: str, splitter_type: Literal["spacy", "pysbd"]) -> list[tuple[str, int, int]]:
    """Split text into sentences. Returns (sentence_text, start_offset, end_offset).

    Protects hyphenated words (e.g., "so-called", "state-of-the-art") from being split.
    """
    splitter = _get_sentence_splitter(splitter_type)

    # Protect hyphenated words by replacing hyphens with non-breaking hyphens
    protected_text, _ = _protect_hyphens(text)

    if splitter_type == "spacy":
        doc = splitter(protected_text)
        results = []
        for sent in doc.sents:
            sent_text = sent.text.strip()
            # Restore regular hyphens
            sent_text = sent_text.replace("‑", "-")
            results.append((sent_text, sent.start_char, sent.end_char))
        return results
    else:
        # pySBD returns list of sentences without offsets
        sentences = splitter.segment(protected_text)
        results = []
        offset = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            # Restore regular hyphens
            sent = sent.replace("‑", "-")
            start = text.find(sent, offset)
            if start == -1:
                start = offset
            end = start + len(sent)
            results.append((sent, start, end))
            offset = end
        return results


# --------------------------------------------------------------------------- #
# Quote Detection
# --------------------------------------------------------------------------- #

def _find_quote_spans(
    paragraph: str,
    quote_pairs: dict[str, str],
    carryover_stack: list[tuple[str, int]] | None = None,
    chapter_char_offset: int = 0,
) -> list[QuoteSpan] | tuple[list[QuoteSpan], list[tuple[str, int]]]:
    """
    Find all quoted spans in a paragraph, handling nesting.

    Args:
        paragraph: Text to process
        quote_pairs: Mapping of opening -> closing quote chars
        carryover_stack: Unclosed quotes from previous paragraph (list of (closer, absolute_start_offset_in_chapter))
        chapter_char_offset: Absolute character offset of this paragraph start within the chapter

    Returns:
        If carryover_stack is None: list[QuoteSpan] (backward compatible)
        If carryover_stack is provided: (spans, new_carryover_stack) - spans found, and unclosed quotes to carry forward
    """
    spans: list[QuoteSpan] = []
    # Start with carryover stack; offsets are absolute within chapter
    stack: list[tuple[str, int]] = list(carryover_stack) if carryover_stack else []
    i = 0
    n = len(paragraph)

    # Check if paragraph starts with a quote character (after whitespace)
    first_non_ws_idx = 0
    while first_non_ws_idx < n and paragraph[first_non_ws_idx].isspace():
        first_non_ws_idx += 1
    para_starts_with_quote_char = first_non_ws_idx < n and paragraph[first_non_ws_idx] in quote_pairs
    para_starts_with_quote = para_starts_with_quote_char
    first_quote_char = paragraph[first_non_ws_idx] if para_starts_with_quote_char else None

    # NEW: Carryover resolution logic
    # If we have carryover and paragraph starts with the SAME character as the expected closer,
    # this is a CONTINUATION MARKER for same-character quotes (e.g., straight ").
    # We should SKIP this quote character and extend the carryover through this paragraph.
    if stack and para_starts_with_quote_char:
        expected_closer = stack[-1][0]
        if first_quote_char == expected_closer:
            # Same-character quote continuation: "Hello / " world."
            # The quote at position 0 is a continuation marker, not a new quote.
            # Skip it and extend the carryover span to cover this paragraph.
            # We do this by NOT pushing a new quote, and letting the carryover
            # naturally extend to the end of this paragraph (handled below).
            i = first_non_ws_idx + 1  # Skip the continuation quote character
        else:
            # Different quote character - could be nested quote or new quote
            # Process normally below
            pass
    elif stack and not para_starts_with_quote:
        # Carryover open but paragraph doesn't start with quote.
        # Convention: continued speech paragraphs MUST start with a quote mark.
        # Drop the carryover - it was likely a mismatched quote or truncated speech.
        stack = []  # Drop carryover

    while i < n:
        ch = paragraph[i]
        abs_pos = chapter_char_offset + i
        if not stack and ch in quote_pairs:
            # Opening quote
            stack.append((quote_pairs[ch], abs_pos))
            i += 1
        elif stack and ch == stack[-1][0]:
            # Closing quote
            closer, abs_start = stack.pop()
            # Find the opener character at the absolute start position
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
            # The quote spans the entire current paragraph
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
        # Carry forward with absolute offset (unchanged)
        new_carryover.append((closer, abs_start))

    # Sort by start position
    spans.sort(key=lambda s: s.start)
    if carryover_stack is None:
        return spans  # Backward compatible: return just the list
    return spans, new_carryover


def _merge_overlapping_spans(spans: list[QuoteSpan], paragraph: str) -> list[QuoteSpan]:
    """Merge overlapping/nested spans, keeping outermost."""
    if not spans:
        return []
    merged = [spans[0]]
    for span in spans[1:]:
        last = merged[-1]
        if span.start <= last.end:
            # Overlapping/nested - extend last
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


# --------------------------------------------------------------------------- #
# Italic Detection
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# Scare Quote Detection
# --------------------------------------------------------------------------- #

_SO_CALLED_WORDS = {
    "so-called", "alleged", "supposed", "self-proclaimed", "would-be",
    "air quotes", "scare quotes",
}

# Legitimate short dialogue patterns (NOT scare quotes) - English only
_DIALOGUE_PARTICLES = {
    "yes", "no", "yeah", "nah", "yep", "nope", "okay", "ok", "sure",
    "alright", "fine", "good", "great", "thanks", "thank you", "sorry",
    "please", "excuse me", "pardon", "what", "huh", "eh", "ah", "oh",
    "uh", "um", "er", "hm", "hmm", "aha", "oh", "ooh", "wow",
}

_DIALOGUE_EXCLAMATIONS = {
    "arg", "argh", "ugh", "ughh", "ughhh", "ah", "aha", "oh", "ooh",
    "wow", "hey", "yo", "oi", "psst", "shh", "hush", "phew", "whew",
    "yay", "yikes", "oops", "whoa", "holy", "damn", "hell", "crap",
}


def _is_legitimate_short_dialogue(text: str, has_nearby_tag: bool) -> bool:
    """Check if short quoted text is legitimate dialogue (not scare quote)."""
    t = text.strip().lower().rstrip(".!?,;:")
    words = t.split()

    # Single word dialogue particles
    if len(words) == 1 and t in _DIALOGUE_PARTICLES:
        return True

    # Exclamations (often all caps or repeated chars)
    if len(words) == 1 and t in _DIALOGUE_EXCLAMATIONS:
        return True

    # Stuttering: "b-but", "i-i", "w-what"
    if re.match(r"^[a-z]-[a-z]", t):
        return True

    # All caps short exclamation (ARGHHH, UGH, etc.)
    if len(words) == 1 and text.isupper() and len(text) >= 2:
        return True

    # Question/exclamation ending suggests real dialogue
    if text.rstrip().endswith(("?", "!")):
        return True

    # Has attribution tag nearby = strong signal it's real dialogue
    if has_nearby_tag:
        return True

    # Single capitalized word (proper name) - e.g., "Su." spoken as address
    if len(words) == 1 and text.strip().rstrip(".!?,;:")[0].isupper():
        return True

    # Single word that looks like a name (capitalized, possibly with punctuation)
    if len(words) == 1 and re.match(r'^[A-Z][a-z]+[.!?]*$', text.strip()):
        return True

    return False


def _is_scare_quote(
    quote_span: QuoteSpan,
    paragraph: str,
    italic_mask: list[bool],
    attribution_tags: list[TagSpan],
    config: BoundaryConfig,
    all_quote_spans: list[QuoteSpan] | None = None,
) -> bool:
    """Score-based scare quote detection."""
    score = 0
    text = quote_span.text.strip()
    words = text.split()

    # Check for legitimate dialogue FIRST (early exit)
    has_nearby_tag = any(
        abs(tag.start - quote_span.start) <= config.scare_quote_max_tag_distance
        for tag in attribution_tags
    )
    if _is_legitimate_short_dialogue(text, has_nearby_tag):
        # But NOT legitimate if it's an inline quote within narration
        # (has non-quote text both before and after in same paragraph)
        if all_quote_spans is not None:
            # Find this span's index
            idx = None
            for i, qs in enumerate(all_quote_spans):
                if qs.start == quote_span.start and qs.end == quote_span.end:
                    idx = i
                    break
            if idx is not None:
                # Check for narration text between this quote and adjacent quotes
                before_text = ""
                after_text = ""
                if idx > 0:
                    before_text = paragraph[all_quote_spans[idx - 1].end:quote_span.start].strip()
                elif quote_span.start > 0:
                    before_text = paragraph[:quote_span.start].strip()

                if idx < len(all_quote_spans) - 1:
                    after_text = paragraph[quote_span.end:all_quote_spans[idx + 1].start].strip()
                elif quote_span.end < len(paragraph):
                    after_text = paragraph[quote_span.end:].strip()

                # If there's narration text on BOTH sides (even short like " or "),
                # and this is a short dialogue particle, it's inline narration
                if before_text and after_text:
                    # Additional check: the surrounding text should look like narration
                    # (not attribution tags like "he said")
                    combined = before_text + " " + after_text
                    if not re.search(r'\b(?:said|asked|replied|whispered|shouted|muttered|called)\b', combined, re.I):
                        pass  # Fall through to scare quote scoring (treat as inline/scare)
                else:
                    return False  # Legitimate dialogue - early exit
        else:
            return False

    # 1. Single word or very short (only if NOT legitimate dialogue)
    if len(words) <= 1:
        score += 3
    elif len(words) <= 3:
        score += 1

    # 2. Wrapped in italics
    if _is_span_italic(paragraph, italic_mask, quote_span.start, quote_span.end):
        score += 2

    # 3. No attribution tag nearby
    if not has_nearby_tag:
        score += 1

    # 4. "so-called" patterns
    text_lower = text.lower()
    for phrase in _SO_CALLED_WORDS:
        if phrase in text_lower:
            score += 3
            break

    # 5. Technical term pattern: "the X technique", "known as Y"
    if re.search(r"\b(?:the|a|an)\s+\w+\s+(?:technique|skill|art|method|style|form)\b", text_lower):
        score += 1

    # 6. Environmental: "the sign read", "the note said"
    if re.search(r"\b(?:sign|note|letter|message|screen|paper)\s+(?:read|said|showed)\b", paragraph.lower()):
        if abs(paragraph.lower().find("read") - quote_span.start) < 50:
            score += 2

    # 7. Nested quote (depth > 1)
    if quote_span.depth > 1:
        score += 2

    # 8. Common scare quote phrases (idioms, ironic phrases)
    _SCARE_QUOTE_PHRASES = {
        "necessary evil", "lesser evil", "greater good", "so to speak",
        "as it were", "if you will", "in a manner of speaking",
        "for lack of a better word", "quote unquote", "air quotes",
    }
    for phrase in _SCARE_QUOTE_PHRASES:
        if phrase in text_lower:
            score += 2
            break

    # 9. Quoted phrase in narration (no dialogue punctuation, 2-4 words)
    if not text.rstrip().endswith(("?", "!", "？", "！")) and 2 <= len(words) <= 4:
        score += 1

    return score >= config.scare_quote_threshold


# --------------------------------------------------------------------------- #
# Attribution Tag Detection
# --------------------------------------------------------------------------- #

def _find_attribution_tags(
    paragraph: str,
    quote_spans: list[QuoteSpan],
    verb_config: AttributionVerbConfig,
    max_distance: int,
) -> list[TagSpan]:
    """Find attribution tags near quote spans."""
    tags: list[TagSpan] = []
    verb_regex = make_attribution_regex(verb_config)

    # First, collect internal tag positions to avoid duplicates with pre/post tags
    internal_tag_ranges: list[tuple[int, int]] = []
    for i in range(len(quote_spans) - 1):
        q1, q2 = quote_spans[i], quote_spans[i + 1]
        if q1.depth == 1 and q2.depth == 1:
            between = paragraph[q1.end:q2.start]
            between_len = len(between)
            for match in re.finditer(verb_regex, between, re.I):
                abs_start = q1.end + match.start()
                abs_end = q1.end + match.end()
                if not is_attribution_context(between, match, verb_config):
                    continue

                # Heuristic to distinguish internal tag vs pre-tag for second quote:
                # Internal tag: "Quote1, he said, Quote2" (verb in between, no character name before)
                # Pre-tag for Q2: "Quote1. CharacterName verb, Quote2" (has name before verb)

                dist_to_q1 = match.start()
                dist_to_q2 = between_len - match.end()
                is_centered = dist_to_q1 <= 50 and dist_to_q2 <= 50

                # Check for character name immediately before verb in "between" text
                # Look at text before the verb match
                before_verb = between[:match.start()].strip()
                has_name_before = bool(re.search(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s*$', before_verb))

                # Only mark as internal if centered and no character name before verb
                # (If there's a name before, it's a pre-tag for Q2, not internal)
                if is_centered and not has_name_before:
                    # For internal tags, expand the span to include the subject/pronoun before the verb
                    # e.g., "I muttered" -> include "I " before "muttered"
                    # Look for pronoun or subject immediately before the verb
                    expanded_start = match.start()
                    # Check for pronoun/subject pattern before verb (e.g., "I ", "he ", "she ", "they ")
                    pronoun_match = re.search(r'\b(I|he|she|they|we|you)\s+$', between[:match.start()], re.I)
                    if pronoun_match:
                        expanded_start = pronoun_match.start()

                    # Also check for name before verb (but not if it's a character name - that's handled by has_name_before)
                    # This catches cases like "John said" where "John" isn't in the character registry yet
                    elif re.search(r'\b[A-Z][a-z]+\s+$', between[:match.start()]):
                        name_match = re.search(r'\b[A-Z][a-z]+\s+$', between[:match.start()])
                        if name_match:
                            expanded_start = name_match.start()

                    expanded_abs_start = q1.end + expanded_start
                    expanded_abs_end = q1.end + match.end()

                    tags.append(TagSpan(
                        text=paragraph[expanded_abs_start:expanded_abs_end].strip(),
                        start=expanded_abs_start,
                        end=expanded_abs_end,
                        verb=match.group(0).lower(),
                        is_internal=True,
                    ))
                    internal_tag_ranges.append((expanded_abs_start, expanded_abs_end))

    # Helper to check if a position range overlaps with any internal tag
    def overlaps_internal(start: int, end: int) -> bool:
        for i_start, i_end in internal_tag_ranges:
            if not (end <= i_start or start >= i_end):  # Overlaps
                return True
        return False

    for qspan in quote_spans:
        if qspan.depth > 1:
            continue  # Skip nested quotes for attribution

        # Search before quote (pre-tag)
        pre_start = max(0, qspan.start - max_distance)
        pre_text = paragraph[pre_start:qspan.start]
        for match in re.finditer(verb_regex, pre_text, re.I):
            abs_start = pre_start + match.start()
            abs_end = pre_start + match.end()
            if overlaps_internal(abs_start, abs_end):
                continue  # Skip - this is an internal tag
            if is_attribution_context(pre_text, match, verb_config):
                tags.append(TagSpan(
                    text=paragraph[abs_start:abs_end].strip(),
                    start=abs_start,
                    end=abs_end,
                    verb=match.group(0).lower(),
                    is_pre=True,
                ))

        # Search after quote (post-tag)
        post_end = min(len(paragraph), qspan.end + max_distance)
        post_text = paragraph[qspan.end:post_end]
        for match in re.finditer(verb_regex, post_text, re.I):
            abs_start = qspan.end + match.start()
            abs_end = qspan.end + match.end()
            if overlaps_internal(abs_start, abs_end):
                continue  # Skip - this is an internal tag
            if is_attribution_context(post_text, match, verb_config):
                tags.append(TagSpan(
                    text=paragraph[abs_start:abs_end].strip(),
                    start=abs_start,
                    end=abs_end,
                    verb=match.group(0).lower(),
                    is_pre=False,
                ))

    # Check for colon attribution (Name: "dialogue")
    # Pattern: word(s) followed by colon, immediately before quote
    # Also matches non-word prefixes like "???: " or "???:" for unknown speakers
    colon_pattern = re.compile(r'(\b[\w\s\-\']+\w|[^\w\s]{1,5})\s*:\s*$')
    for qspan in quote_spans:
        if qspan.depth > 1:
            continue
        # Check text immediately before quote for colon pattern
        pre_start = max(0, qspan.start - 100)
        pre_text = paragraph[pre_start:qspan.start]
        # Look for colon at end of pre_text
        match = colon_pattern.search(pre_text.rstrip())
        if match:
            abs_start = pre_start + match.start()
            abs_end = pre_start + match.end()
            if not overlaps_internal(abs_start, abs_end):
                tags.append(TagSpan(
                    text=paragraph[abs_start:abs_end].strip(),
                    start=abs_start,
                    end=abs_end,
                    verb="colon",
                    is_pre=True,
                ))

    return tags


# --------------------------------------------------------------------------- #
# Fragment Assembly
# --------------------------------------------------------------------------- #

def _split_at_italic_boundaries(text: str, base_offset: int, italic_mask: list[bool]) -> list[tuple[str, int, int]]:
    """Split text at italic boundaries. Returns (sub_text, abs_start, abs_end)."""
    if not text:
        return []

    results = []
    current_start = 0
    current_italic = None

    for i, ch in enumerate(text):
        abs_idx = base_offset + i
        if abs_idx >= len(italic_mask):
            break
        is_ital = italic_mask[abs_idx]

        if current_italic is None:
            current_italic = is_ital
        elif is_ital != current_italic:
            # Boundary found
            sub_text = text[current_start:i]
            if sub_text.strip():
                results.append((sub_text, base_offset + current_start, base_offset + i))
            current_start = i
            current_italic = is_ital

    # Last segment
    sub_text = text[current_start:]
    if sub_text.strip():
        results.append((sub_text, base_offset + current_start, base_offset + len(text)))

    return results


def _build_fragments(
    paragraph: str,
    paragraph_idx: int,
    chapter_idx: int,
    scene_break_before: bool,
    quote_spans: list[QuoteSpan],
    attribution_tags: list[TagSpan],
    verb_config: AttributionVerbConfig,
    splitter_type: Literal["spacy", "pysbd"],
    scare_quote_threshold: int,
    max_group_distance: int,
) -> list[_LineFragment]:
    """Build line fragments from paragraph with quote/attribution awareness."""
    fragments: list[_LineFragment] = []
    italic_mask = _italic_mask(paragraph)

    # Determine scare quotes
    scare_spans = set()
    for i, qspan in enumerate(quote_spans):
        if qspan.quoted and _is_scare_quote(qspan, paragraph, italic_mask, attribution_tags, type('Config', (), {
            'scare_quote_threshold': scare_quote_threshold,
            'scare_quote_max_tag_distance': max_group_distance,
        })(), all_quote_spans=quote_spans):
            scare_spans.add(i)

    # Build regions: alternating non-quote / quote
    # Each region: (text, quoted, is_scare_quote, quote_idx, char_start, char_end)
    regions: list[tuple[str, bool, bool, int, int, int]] = []
    last_end = 0
    for i, qspan in enumerate(quote_spans):
        is_scare = i in scare_spans

        # Non-quote region before this quote
        if qspan.start > last_end:
            text = paragraph[last_end:qspan.start]
            regions.append((text, False, False, -1, last_end, qspan.start))

        # Quote region - use inner text (without quote marks)
        # For scare quotes: keep as separate region with is_scare_quote=True
        regions.append((qspan.text, True, is_scare, i, qspan.start + 1, qspan.end - 1))
        last_end = qspan.end

    if last_end < len(paragraph):
        text = paragraph[last_end:]
        regions.append((text, False, False, -1, last_end, len(paragraph)))

    # Pre-compute internal tags between quotes for easier lookup
    # Map: quote_index -> internal_tag (the tag between this quote and the next)
    internal_tags_by_quote: dict[int, TagSpan] = {}
    for tag in attribution_tags:
        if tag.is_internal:
            # Find which quote this is internal to (between quote i and i+1)
            for i in range(len(quote_spans) - 1):
                q1, q2 = quote_spans[i], quote_spans[i + 1]
                if q1.end <= tag.start and tag.end <= q2.start:
                    internal_tags_by_quote[i] = tag
                    break

    # Split each region by italic boundaries, then by sentence
    for region_idx, (region_text, quoted, scare, q_idx, r_start, r_end) in enumerate(regions):
        # Don't strip region_text - keep original for correct offsets
        # Skip entirely whitespace regions
        if not region_text or region_text.isspace():
            continue

        # Check if this region contains an attribution tag
        is_attr_region = False
        region_tags: list[TagSpan] = []
        for tag in attribution_tags:
            if tag.start >= r_start and tag.end <= r_end:
                is_attr_region = True
                region_tags.append(tag)

        # For QUOTED regions: do NOT split at italic boundaries
        # Italic inside quotes (e.g., "like *Memento*") should stay as one fragment
        # For NON-QUOTE regions: split at italic boundaries as before
        if quoted and not scare:
            # Quoted region - keep as ONE fragment, no italic splitting
            italic_segments = [(region_text, r_start, r_end)]
        else:
            # Split at italic boundaries first
            italic_segments = _split_at_italic_boundaries(region_text, r_start, italic_mask)

        for seg_text, seg_start, seg_end in italic_segments:
            # Strip segment text but keep track of actual content bounds
            stripped_text = seg_text.strip()
            if not stripped_text:
                continue
            # Calculate actual content start/end within the segment
            first_non_ws = 0
            while first_non_ws < len(seg_text) and seg_text[first_non_ws].isspace():
                first_non_ws += 1
            last_non_ws = len(seg_text) - 1
            while last_non_ws >= 0 and seg_text[last_non_ws].isspace():
                last_non_ws -= 1
            actual_seg_start = seg_start + first_non_ws
            actual_seg_end = seg_start + last_non_ws + 1

            # Check if this segment is fully italic
            seg_italic = False
            content_indices = [i for i in range(actual_seg_start, actual_seg_end) if i < len(italic_mask) and not paragraph[i].isspace()]
            if content_indices and all(italic_mask[i] for i in content_indices):
                seg_italic = True

            # Check if this segment contains an attribution tag
            is_attr_seg = False
            seg_tags: list[TagSpan] = []
            if is_attr_region:
                for tag in region_tags:
                    if tag.start >= actual_seg_start and tag.end <= actual_seg_end:
                        is_attr_seg = True
                        seg_tags.append(tag)

            # For quoted dialogue: keep as ONE line (internal tags are handled separately)
            # For narration/other: split by sentence
            if quoted and not scare:
                # Quoted region - keep as one fragment (no sentence splitting, no italic splitting)
                fragments.append(_LineFragment(
                    text=stripped_text,
                    quoted=True,
                    italic=seg_italic,
                    char_start=actual_seg_start,
                    char_end=actual_seg_end,
                    scare_quote=False,
                    scene_break_before=scene_break_before and region_idx == 0 and len(fragments) == 0,
                    is_attribution=False,
                    chapter=chapter_idx,
                    paragraph=paragraph_idx,
                ))

                # Check if there's an internal tag AFTER this quote (between this quote and the next)
                if q_idx in internal_tags_by_quote:
                    tag = internal_tags_by_quote[q_idx]
                    # The internal tag belongs to the non-quote region after this quote
                    # We'll handle it when processing that region
                    pass

            else:
                # Non-quote region (narration, scare quote, or between quotes)
                # Check for internal attribution tags in this segment
                internal_tag_in_seg = None
                for tag in seg_tags:
                    if tag.is_internal:
                        internal_tag_in_seg = tag
                        break

                if internal_tag_in_seg:
                    # INTERNAL TAG: merge into SINGLE fragment (don't split "I muttered" into "I" + "muttered")
                    # The tag span already covers the full attribution text
                    # Create ONE fragment for the entire internal tag
                    tag_text = paragraph[internal_tag_in_seg.start:internal_tag_in_seg.end].strip()
                    fragments.append(_LineFragment(
                        text=tag_text,
                        quoted=False,
                        italic=seg_italic,
                        char_start=internal_tag_in_seg.start,
                        char_end=internal_tag_in_seg.end,
                        scare_quote=False,
                        scene_break_before=scene_break_before and region_idx == 0 and len(fragments) == 0,
                        is_attribution=True,
                        chapter=chapter_idx,
                        paragraph=paragraph_idx,
                    ))

                    # Text BEFORE the internal tag (if any) -> narration fragment
                    before_tag_text = paragraph[actual_seg_start:internal_tag_in_seg.start].strip()
                    if before_tag_text:
                        fragments.append(_LineFragment(
                            text=before_tag_text,
                            quoted=False,
                            italic=seg_italic,
                            char_start=actual_seg_start,
                            char_end=internal_tag_in_seg.start,
                            scare_quote=False,
                            scene_break_before=scene_break_before and region_idx == 0 and len(fragments) == 0,
                            is_attribution=False,
                            chapter=chapter_idx,
                            paragraph=paragraph_idx,
                        ))

                    # Text AFTER the internal tag (if any) -> narration fragment
                    after_tag_text = paragraph[internal_tag_in_seg.end:actual_seg_end].strip()
                    if after_tag_text:
                        fragments.append(_LineFragment(
                            text=after_tag_text,
                            quoted=False,
                            italic=seg_italic,
                            char_start=internal_tag_in_seg.end,
                            char_end=actual_seg_end,
                            scare_quote=False,
                            scene_break_before=False,
                            is_attribution=False,
                            chapter=chapter_idx,
                            paragraph=paragraph_idx,
                        ))
                else:
                    # Regular narration/scare quote: split by sentence
                    sentences = _split_sentences(stripped_text, splitter_type)
                    for sent_text, s_start, s_end in sentences:
                        abs_start = actual_seg_start + s_start
                        abs_end = actual_seg_start + s_end

                        # Check if this sentence CONTAINS an attribution tag
                        is_attribution = False
                        if is_attr_seg:
                            for tag in seg_tags:
                                if tag.start >= abs_start and tag.end <= abs_end:
                                    is_attribution = True
                                    break

                        fragments.append(_LineFragment(
                            text=sent_text,
                            quoted=quoted and not scare,
                            italic=seg_italic,
                            char_start=abs_start,
                            char_end=abs_end,
                            scare_quote=scare,
                            scene_break_before=scene_break_before and region_idx == 0 and len(fragments) == 0,
                            is_attribution=is_attribution,
                            chapter=chapter_idx,
                            paragraph=paragraph_idx,
                        ))

    return fragments


def _assign_groups_and_tags(
    fragments: list[_LineFragment],
    attribution_tags: list[TagSpan],
    max_group_distance: int,
    global_line_start: int = 0,
) -> None:
    """Assign group_id and tag_of (global line index) to fragments.

    Each dialogue unit (quote + its attribution tag) gets its own group_id.
    Internal attribution tags (between two quotes) cause both quotes to share
    the same group_id since they share the same attribution tag.
    """
    # First, identify internal tags and which quotes they connect
    # Map: internal_tag_fragment_idx -> (prev_quote_fragment_idx, next_quote_fragment_idx)
    internal_tag_connections: dict[int, tuple[int, int]] = {}

    # Find all quote fragments (non-scare) and internal attribution fragments
    quote_frags: list[tuple[int, _LineFragment]] = []  # (frag_idx, frag)
    internal_attr_frags: list[tuple[int, _LineFragment]] = []  # (frag_idx, frag)

    for idx, frag in enumerate(fragments):
        if frag.quoted and not frag.scare_quote:
            quote_frags.append((idx, frag))
        elif frag.is_attribution:
            # Check if this attribution fragment corresponds to an internal tag
            for tag in attribution_tags:
                if tag.is_internal and tag.start >= frag.char_start and tag.end <= frag.char_end:
                    internal_attr_frags.append((idx, frag))
                    break

    # Connect internal tags to surrounding quotes
    for attr_idx, attr_frag in internal_attr_frags:
        # Find quote before and after this internal tag
        prev_quote_idx = None
        next_quote_idx = None

        # Previous quote (closest before the tag)
        for q_idx, q_frag in reversed(quote_frags):
            if q_frag.char_end <= attr_frag.char_start:
                prev_quote_idx = q_idx
                break

        # Next quote (closest after the tag)
        for q_idx, q_frag in quote_frags:
            if q_frag.char_start >= attr_frag.char_end:
                next_quote_idx = q_idx
                break

        if prev_quote_idx is not None and next_quote_idx is not None:
            internal_tag_connections[attr_idx] = (prev_quote_idx, next_quote_idx)

    # Now assign groups
    group_id = 0
    quote_group: dict[int, int] = {}  # fragment_idx -> group_id
    quote_tag_of: dict[int, int] = {}  # fragment_idx -> tag_of (global index)
    processed_quotes: set[int] = set()

    # First, handle quotes connected by internal tags
    # For each internal tag connection, assign the same group to both quotes
    for attr_idx, (prev_q_idx, next_q_idx) in internal_tag_connections.items():
        if prev_q_idx in processed_quotes or next_q_idx in processed_quotes:
            continue  # Already processed

        group_id += 1
        current_group = group_id

        # The tag_of for both quotes should be the internal tag fragment
        tag_of_global = global_line_start + attr_idx

        # Assign to both quotes
        for q_idx in (prev_q_idx, next_q_idx):
            q_frag = fragments[q_idx]
            quote_group[q_idx] = current_group
            quote_tag_of[q_idx] = tag_of_global
            q_frag.group_id = current_group
            q_frag.tag_of = tag_of_global
            processed_quotes.add(q_idx)

        # Also assign the internal tag fragment to this group
        tag_frag = fragments[attr_idx]
        tag_frag.group_id = current_group
        tag_frag.tag_of = None

    # Then, process remaining quotes (not connected via internal tags)
    for q_idx, q_frag in quote_frags:
        if q_idx in processed_quotes:
            continue

        # Find best attribution tag for this quote
        best_tag_idx = None
        best_distance = max_group_distance + 1

        for tag in attribution_tags:
            distance = abs(tag.start - q_frag.char_start)
            if distance <= max_group_distance and distance < best_distance:
                # Find the fragment index for this tag
                for j, f in enumerate(fragments):
                    if f.char_start <= tag.start < f.char_end:
                        best_tag_idx = j
                        best_distance = distance
                        break

        global_tag_of = global_line_start + best_tag_idx if best_tag_idx is not None else None
        best_tag_global_idx = global_line_start + best_tag_idx if best_tag_idx is not None else None

        # Check if same tag as previous non-internal quote
        current_group = None
        prev_quote_group = None
        prev_quote_tag_global = None
        for p_q_idx, p_q_frag in reversed(quote_frags):
            if p_q_frag.char_end <= q_frag.char_start and p_q_idx in quote_group:
                prev_quote_group = quote_group[p_q_idx]
                prev_quote_tag_global = quote_tag_of.get(p_q_idx)
                break

        if (prev_quote_tag_global is not None
            and best_tag_global_idx is not None
            and best_tag_global_idx == prev_quote_tag_global):
            # Same attribution tag as previous quote (should be rare for non-internal)
            current_group = prev_quote_group
        else:
            # New dialogue unit
            group_id += 1
            current_group = group_id

        # Assign group to this quote fragment
        quote_group[q_idx] = current_group
        quote_tag_of[q_idx] = global_tag_of
        q_frag.group_id = current_group
        q_frag.tag_of = global_tag_of

        # Assign group to the attribution tag fragment
        if best_tag_idx is not None and best_tag_idx < len(fragments):
            tag_frag = fragments[best_tag_idx]
            if tag_frag.is_attribution:
                tag_frag.group_id = current_group
                tag_frag.tag_of = None

    # All other fragments get no group
    for frag in fragments:
        if not (frag.quoted and not frag.scare_quote) and not frag.is_attribution:
            frag.group_id = None
            frag.tag_of = None


# --------------------------------------------------------------------------- #
# Main Pipeline
# --------------------------------------------------------------------------- #

def split_boundary(
    preprocess_result: PreprocessResult,
    config: BoundaryConfig | None = None,
) -> list[RawLine]:
    """Stage 2: Split paragraphs into lines with quote/attribution grouping."""
    config = config or BoundaryConfig()
    verb_config = build_verb_config(config.custom_attribution_verbs)

    all_paragraph_fragments: list[list[_LineFragment]] = []
    all_paragraph_attribution_tags: list[list[TagSpan]] = []
    all_paragraph_infos: list[tuple[int, int, bool]] = []  # (chapter_idx, paragraph_idx, scene_break_before)

    for chapter in preprocess_result.chapters:
        # Carryover stack for unclosed quotes across paragraphs within this chapter
        # Stores (closer_char, absolute_start_offset_in_chapter)
        carryover_stack: list[tuple[str, int]] = []
        chapter_char_offset = 0

        for paragraph in chapter.paragraphs:
            # Find quote spans (with carryover from previous paragraph)
            quote_spans, carryover_stack = _find_quote_spans(
                paragraph.text, config.quote_pairs, carryover_stack, chapter_char_offset
            )

            # Scene breaks reset quote carryover
            if paragraph.scene_break_before:
                carryover_stack = []

            # Find attribution tags
            attribution_tags = _find_attribution_tags(
                paragraph.text,
                quote_spans,
                verb_config,
                config.max_attribution_distance,
            )

            # Build fragments
            fragments = _build_fragments(
                paragraph=paragraph.text,
                paragraph_idx=paragraph.index,
                chapter_idx=chapter.index,
                scene_break_before=paragraph.scene_break_before,
                quote_spans=quote_spans,
                attribution_tags=attribution_tags,
                verb_config=verb_config,
                splitter_type=config.sentence_splitter,
                scare_quote_threshold=config.scare_quote_threshold,
                max_group_distance=config.max_attribution_distance,
            )

            # Store for global group assignment later
            all_paragraph_fragments.append(fragments)
            all_paragraph_attribution_tags.append(attribution_tags)
            all_paragraph_infos.append((chapter.index, paragraph.index, paragraph.scene_break_before))

            chapter_char_offset += len(paragraph.text) + 1  # +1 for newline

    # Pass 2: Convert fragments to RawLines with global indices, assign groups
    return _finalize_lines(
        all_paragraph_fragments,
        all_paragraph_attribution_tags,
        all_paragraph_infos,
        config.max_attribution_distance,
    )


def _finalize_lines(
    all_paragraph_fragments: list[list[_LineFragment]],
    all_paragraph_attribution_tags: list[list[TagSpan]],
    all_paragraph_infos: list[tuple[int, int, bool]],
    max_group_distance: int,
) -> list[RawLine]:
    """Convert fragments to RawLines, assign global line indices, groups, and tag_of.

    Group assignment is done per-paragraph since attribution tags are paragraph-local.
    Group IDs are then renumbered globally to be unique across paragraphs.
    """
    raw_lines: list[RawLine] = []
    global_group_counter = 0
    global_line_counter = 0

    for para_idx, (fragments, attr_tags, (ch_idx, p_idx, scene_break)) in enumerate(
        zip(all_paragraph_fragments, all_paragraph_attribution_tags, all_paragraph_infos)
    ):
        # Update chapter/paragraph on fragments
        for i, frag in enumerate(fragments):
            frag.chapter = ch_idx
            frag.paragraph = p_idx
            # scene_break_before only on the FIRST fragment of this paragraph
            frag.scene_break_before = scene_break and i == 0

        # Assign groups within this paragraph (using local fragment indices)
        _assign_groups_and_tags(fragments, attr_tags, max_group_distance, global_line_counter)

        # Renumber group_ids to be globally unique
        # Map local group_id -> global group_id
        local_to_global_group: dict[int, int] = {}
        for frag in fragments:
            if frag.group_id is not None:
                if frag.group_id not in local_to_global_group:
                    global_group_counter += 1
                    local_to_global_group[frag.group_id] = global_group_counter
                frag.group_id = local_to_global_group[frag.group_id]

            # tag_of is already a global line index from _assign_groups_and_tags
            # (it uses global_line_start parameter)

        # Convert fragments to RawLines
        for frag in fragments:
            raw_lines.append(RawLine(
                chapter=frag.chapter,
                paragraph=frag.paragraph,
                text=frag.text,
                quoted=frag.quoted,
                italic=frag.italic,
                char_start=frag.char_start,
                char_end=frag.char_end,
                scare_quote=frag.scare_quote,
                scene_break_before=frag.scene_break_before,
                group_id=frag.group_id,
                tag_of=frag.tag_of,
            ))

        global_line_counter += len(fragments)

    return raw_lines


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def preprocess_to_boundary(
    source: str,
    config: BoundaryConfig | None = None,
) -> tuple[PreprocessResult, list[RawLine]]:
    """Run Stage 0 + Stage 1 + Stage 2."""
    from src.converterv2.c0_preprocess import preprocess
    from src.converterv2.c1_inventory import build_inventory, CharacterConfig

    prep_result = preprocess(source, config.preprocess if config else None, is_text=True)
    inventory = build_inventory(prep_result, config.characters if config else CharacterConfig())
    beats = split_boundary(prep_result, config)
    return prep_result, beats


if __name__ == "__main__":
    import sys
    from src.converterv2.c0_preprocess import preprocess

    text = sys.argv[1] if len(sys.argv) > 1 else (
        'Chapter 1\n\n'
        'Lin Feng stared at the blade. "I won\'t lose," he said.\n\n'
        'The elder nodded. "Good."\n\n'
        '*Why is my heart racing?*\n\n'
        'He called it a "necessary evil" and moved on.'
    )

    prep = preprocess(text, is_text=True)
    beats = split_boundary(prep)

    print(f"{len(beats)} lines:")
    for i, ln in enumerate(beats):
        tags = []
        if ln.quoted:
            tags.append("Q")
        if ln.italic:
            tags.append("I")
        if ln.scare_quote:
            tags.append("SQ")
        if ln.group_id:
            tags.append(f"G{ln.group_id}")
        if ln.tag_of is not None:
            tags.append(f"T{ln.tag_of}")
        tag_str = f"[{'/'.join(tags)}]" if tags else "[N]"
        print(f"  {i:3d} {tag_str} ch{ln.chapter} p{ln.paragraph} | {ln.text}")