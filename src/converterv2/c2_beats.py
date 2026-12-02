"""Pipeline 1 v2, Stage 2: Line Splitting (Corpus B).

Splits paragraphs at quote boundaries, then by sentence.
Groups quotes with attribution tags (group_id, tag_of).
Flags scare quotes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from src.converterv2.config import BeatsConfig, load_config
from src.converterv2.models import Chapter, Paragraph, PreprocessResult, RawLine
from src.converterv2.attribution_verbs import (
    AttributionVerbConfig,
    build_verb_config,
    make_attribution_regex,
    is_attribution_context,
)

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


def _split_sentences(text: str, splitter_type: Literal["spacy", "pysbd"]) -> list[tuple[str, int, int]]:
    """Split text into sentences. Returns (sentence_text, start_offset, end_offset)."""
    splitter = _get_sentence_splitter(splitter_type)

    if splitter_type == "spacy":
        doc = splitter(text)
        return [(sent.text.strip(), sent.start_char, sent.end_char) for sent in doc.sents]
    else:
        # pySBD returns list of sentences without offsets
        sentences = splitter.segment(text)
        results = []
        offset = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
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

def _find_quote_spans(paragraph: str, quote_pairs: dict[str, str]) -> list[QuoteSpan]:
    """Find all quoted spans in a paragraph, handling nesting."""
    spans: list[QuoteSpan] = []
    stack: list[tuple[str, int]] = []  # (closer, start_pos)
    i = 0
    n = len(paragraph)

    while i < n:
        ch = paragraph[i]
        if not stack and ch in quote_pairs:
            # Opening quote
            stack.append((quote_pairs[ch], i))
            i += 1
        elif stack and ch == stack[-1][0]:
            # Closing quote
            closer, start = stack.pop()
            opener = paragraph[start]
            quoted_text = paragraph[start + 1:i]
            spans.append(QuoteSpan(
                text=quoted_text,
                quoted=True,
                start=start,
                end=i + 1,
                opener=opener,
                closer=closer,
                depth=len(stack) + 1,
            ))
            i += 1
        else:
            i += 1

    # Unclosed quotes run to end of paragraph
    for closer, start in stack:
        opener = paragraph[start]
        quoted_text = paragraph[start + 1:]
        spans.append(QuoteSpan(
            text=quoted_text,
            quoted=True,
            start=start,
            end=n,
            opener=opener,
            closer=closer,
            depth=len(stack),
        ))

    # Sort by start position
    spans.sort(key=lambda s: s.start)
    return spans


def _merge_overlapping_spans(spans: list[QuoteSpan]) -> list[QuoteSpan]:
    """Merge overlapping/nested spans, keeping outermost."""
    if not spans:
        return []
    merged = [spans[0]]
    for span in spans[1:]:
        last = merged[-1]
        if span.start <= last.end:
            # Overlapping/nested - extend last
            merged[-1] = QuoteSpan(
                text=paragraph[last.start:span.end],  # will be fixed below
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

    return False


def _is_scare_quote(
    quote_span: QuoteSpan,
    paragraph: str,
    italic_mask: list[bool],
    attribution_tags: list[TagSpan],
    config: BeatsConfig,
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

    for qspan in quote_spans:
        if qspan.depth > 1:
            continue  # Skip nested quotes for attribution

        # Search before quote (pre-tag)
        pre_start = max(0, qspan.start - max_distance)
        pre_text = paragraph[pre_start:qspan.start]
        for match in re.finditer(verb_regex, pre_text, re.I):
            abs_start = pre_start + match.start()
            abs_end = pre_start + match.end()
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
            if is_attribution_context(post_text, match, verb_config):
                tags.append(TagSpan(
                    text=paragraph[abs_start:abs_end].strip(),
                    start=abs_start,
                    end=abs_end,
                    verb=match.group(0).lower(),
                    is_pre=False,
                ))

    # Check for internal tags (between two quotes)
    for i in range(len(quote_spans) - 1):
        q1, q2 = quote_spans[i], quote_spans[i + 1]
        if q1.depth == 1 and q2.depth == 1:
            between = paragraph[q1.end:q2.start]
            for match in re.finditer(verb_regex, between, re.I):
                abs_start = q1.end + match.start()
                abs_end = q1.end + match.end()
                if is_attribution_context(between, match, verb_config):
                    tags.append(TagSpan(
                        text=paragraph[abs_start:abs_end].strip(),
                        start=abs_start,
                        end=abs_end,
                        verb=match.group(0).lower(),
                        is_internal=True,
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
        })()):
            scare_spans.add(i)

    # Build regions: alternating non-quote / quote
    # Each region: (text, quoted, scare, quote_idx, char_start, char_end)
    regions: list[tuple[str, bool, bool, int, int, int]] = []
    last_end = 0
    for i, qspan in enumerate(quote_spans):
        # Non-quote region before this quote
        if qspan.start > last_end:
            text = paragraph[last_end:qspan.start]
            regions.append((text, False, False, -1, last_end, qspan.start))
        # Quote region - use inner text (without quote marks)
        is_scare = i in scare_spans
        regions.append((qspan.text, True, is_scare, i, qspan.start + 1, qspan.end - 1))
        last_end = qspan.end
    if last_end < len(paragraph):
        text = paragraph[last_end:]
        regions.append((text, False, False, -1, last_end, len(paragraph)))

    # Split each region by italic boundaries, then by sentence
    for region_idx, (region_text, quoted, scare, q_idx, r_start, r_end) in enumerate(regions):
        region_text = region_text.strip()
        if not region_text:
            continue

        # Check if this region contains an attribution tag
        is_attr_region = False
        for tag in attribution_tags:
            if tag.start >= r_start and tag.end <= r_end:
                is_attr_region = True
                break

        # Split at italic boundaries first
        italic_segments = _split_at_italic_boundaries(region_text, r_start, italic_mask)

        for seg_text, seg_start, seg_end in italic_segments:
            seg_text = seg_text.strip()
            if not seg_text:
                continue

            # Check if this segment is fully italic
            seg_italic = False
            content_indices = [i for i in range(seg_start, seg_end) if i < len(italic_mask) and not paragraph[i].isspace()]
            if content_indices and all(italic_mask[i] for i in content_indices):
                seg_italic = True

            # Check if this segment contains an attribution tag
            is_attr_seg = False
            if is_attr_region:
                for tag in attribution_tags:
                    if tag.start >= seg_start and tag.end <= seg_end:
                        is_attr_seg = True
                        break

            # Then split by sentence
            sentences = _split_sentences(seg_text, splitter_type)
            for sent_text, s_start, s_end in sentences:
                abs_start = seg_start + s_start
                abs_end = seg_start + s_end

                # Check if this sentence CONTAINS an attribution tag
                is_attribution = False
                if is_attr_seg:
                    for tag in attribution_tags:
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
                ))

    return fragments


def _assign_groups_and_tags(
    fragments: list[_LineFragment],
    attribution_tags: list[TagSpan],
    max_group_distance: int,
) -> None:
    """Assign group_id and tag_of to fragments."""
    group_id = 0
    i = 0
    while i < len(fragments):
        frag = fragments[i]

        if frag.is_attribution:
            # Attribution tag - may connect to previous/next quoted fragments
            group_id += 1
            frag.group_id = group_id
            frag.tag_of = None  # Tags don't point to anything
            i += 1
            continue

        if frag.quoted and not frag.scare_quote:
            # Start of a dialogue group
            group_id += 1
            current_group = group_id

            # Find attribution tag for this quote
            tag_idx = None
            for tag in attribution_tags:
                # Tag immediately before or after this fragment
                if abs(tag.start - frag.char_start) <= max_group_distance:
                    # Find the fragment index for this tag
                    for j, f in enumerate(fragments):
                        if f.char_start <= tag.start < f.char_end:
                            tag_idx = j
                            break
                    if tag_idx is not None:
                        break

            # Assign group to this and following fragments until next non-dialogue
            j = i
            while j < len(fragments):
                f = fragments[j]
                if f.quoted and not f.scare_quote:
                    f.group_id = current_group
                    f.tag_of = tag_idx
                    j += 1
                elif f.is_attribution and tag_idx is not None and j == tag_idx:
                    f.group_id = current_group
                    j += 1
                else:
                    break
            i = j
        else:
            # Narration or scare quote - no group
            frag.group_id = None
            frag.tag_of = None
            i += 1


# --------------------------------------------------------------------------- #
# Main Pipeline
# --------------------------------------------------------------------------- #

def split_beats(
    preprocess_result: PreprocessResult,
    config: BeatsConfig | None = None,
) -> list[RawLine]:
    """Stage 2: Split paragraphs into lines with quote/attribution grouping."""
    config = config or BeatsConfig()
    verb_config = build_verb_config(config.custom_attribution_verbs)

    all_lines: list[RawLine] = []
    line_counter = 0

    for chapter in preprocess_result.chapters:
        for paragraph in chapter.paragraphs:
            # Find quote spans
            quote_spans = _find_quote_spans(paragraph.text, config.quote_pairs)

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

            # Assign groups and tag references
            _assign_groups_and_tags(fragments, attribution_tags, config.max_attribution_distance)

            # Convert to RawLine
            for frag in fragments:
                all_lines.append(RawLine(
                    chapter=chapter.index,
                    paragraph=paragraph.index,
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
                line_counter += 1

    return all_lines


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def preprocess_to_beats(
    source: str,
    config: BeatsConfig | None = None,
) -> tuple[PreprocessResult, list[RawLine]]:
    """Run Stage 0 + Stage 1 + Stage 2."""
    from src.converterv2.c0_preprocess import preprocess
    from src.converterv2.c1_inventory import build_inventory, CharacterConfig

    prep_result = preprocess(source, config.preprocess if config else None, is_text=True)
    inventory = build_inventory(prep_result, config.characters if config else CharacterConfig())
    beats = split_beats(prep_result, config)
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
    beats = split_beats(prep)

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