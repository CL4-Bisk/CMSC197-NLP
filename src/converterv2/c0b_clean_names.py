"""Pipeline 1 v2, Stage 0.5: Character Name Cleaning for Stage 1.

Normalizes punctuation/special characters by replacing with spaces,
to improve NER entity boundary detection on names with suffixes,
possessives, and special characters.

Input: PreprocessResult (from Stage 0)
Output: Cleaned text for NER + character offset mapping (clean ↔ original)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from src.converterv2.models import Chapter, Paragraph, PreprocessResult

# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class CleanMap:
    """Mapping from cleaned text offsets to original text offsets."""
    clean_text: str
    original_text: str
    # For each character in clean_text, the corresponding index in original_text
    # -1 means this clean char was inserted (e.g., space replacement)
    clean_to_original: list[int]
    # For each character in original_text, the corresponding index in clean_text
    # -1 means this original char was removed/merged
    original_to_clean: list[int]


@dataclass
class CleanResult:
    """Result of cleaning for one chapter."""
    chapter_index: int
    clean_paragraphs: list[str]  # Cleaned paragraph texts
    paragraph_maps: list[CleanMap]  # Offset maps per paragraph


# --------------------------------------------------------------------------- #
# Cleaning rules
# --------------------------------------------------------------------------- #

# Characters to replace with space
_PUNCT_TO_SPACE = set(
    '!"#$%&()*+,./:;<=>?@[\\]^_`{|}~'  # Standard punctuation
    + '“”‘’'  # Curly quotes
    + '、。，．・：；？！「」『』【】（）《》〈〉〔〕〖〗'  # CJK punctuation
    + '—–'  # Em/en dashes
)

# Characters to remove entirely (not replaced with space)
_CHARS_TO_REMOVE = set(
    '​‌‍⁠﻿­'  # Invisible chars
    + ' '  # NBSP
)

# Possessive patterns (replaced with space)
_POSSESSIVE_PATTERNS = [
    (re.compile(r"['’]s\b", re.IGNORECASE), " "),  # 's / ’s at word boundary
    (re.compile(r"['’]\b"), " "),  # Standalone apostrophe at word boundary
]

# Hyphen handling: replace hyphens between letters with space
# e.g., "Emilia-tan" → "Emilia tan", but keep "non-existent" → "non existent"
_HYPHEN_PATTERN = re.compile(r"(?<=[a-zA-Z])-(?=[a-zA-Z])")

# Multiple spaces normalization
_MULTI_SPACE = re.compile(r"\s+")


def _clean_text(text: str) -> tuple[str, list[int], list[int]]:
    """
    Clean text by replacing punctuation with spaces.

    Returns:
        (clean_text, clean_to_original, original_to_clean)
        - clean_to_original[i] = index in original text for clean_text[i], or -1 if inserted
        - original_to_clean[i] = index in clean text for original_text[i], or -1 if removed
    """
    original = text
    clean_chars = []
    clean_to_original = []
    original_to_clean = []

    i = 0
    n = len(original)

    while i < n:
        ch = original[i]
        orig_idx = i

        # Check for possessive patterns first (multi-char)
        matched_possessive = False
        for pattern, replacement in _POSSESSIVE_PATTERNS:
            match = pattern.match(original, i)
            if match:
                # Add replacement (space)
                for _ in replacement:
                    clean_chars.append(' ')
                    clean_to_original.append(orig_idx)
                # Map original chars to clean
                for j in range(match.start(), match.end()):
                    original_to_clean.append(len(clean_chars) - 1)
                i = match.end()
                matched_possessive = True
                break

        if matched_possessive:
            continue

        # Check for hyphen between letters
        if ch == '-' and i > 0 and i < n - 1:
            prev = original[i - 1]
            nxt = original[i + 1]
            if prev.isalpha() and nxt.isalpha():
                # Replace hyphen with space
                clean_chars.append(' ')
                clean_to_original.append(orig_idx)
                original_to_clean.append(len(clean_chars) - 1)
                i += 1
                continue

        # Check for punctuation to replace with space
        if ch in _PUNCT_TO_SPACE:
            clean_chars.append(' ')
            clean_to_original.append(orig_idx)
            original_to_clean.append(len(clean_chars) - 1)
            i += 1
            continue

        # Check for chars to remove
        if ch in _CHARS_TO_REMOVE:
            original_to_clean.append(-1)
            i += 1
            continue

        # Regular character - keep as-is
        clean_chars.append(ch)
        clean_to_original.append(orig_idx)
        original_to_clean.append(len(clean_chars) - 1)
        i += 1

    # Normalize multiple spaces
    clean_text = ''.join(clean_chars)
    clean_text = _MULTI_SPACE.sub(' ', clean_text).strip()

    # Rebuild mapping after space normalization
    # This is approximate but sufficient for offset mapping
    final_clean_to_original = []
    final_original_to_clean = [-1] * len(original)

    clean_idx = 0
    orig_idx = 0
    for i, mapped in enumerate(clean_to_original):
        if clean_idx < len(clean_text) and clean_text[clean_idx] != ' ':
            final_clean_to_original.append(mapped)
            if mapped >= 0:
                final_original_to_clean[mapped] = clean_idx
            clean_idx += 1
        elif clean_idx < len(clean_text):
            final_clean_to_original.append(-1)
            clean_idx += 1

    return clean_text, final_clean_to_original, final_original_to_clean


def clean_paragraph(paragraph: Paragraph) -> tuple[str, CleanMap]:
    """
    Clean a paragraph for NER.

    Returns:
        (clean_text, CleanMap)
    """
    clean_text, clean_to_original, original_to_clean = _clean_text(paragraph.text)
    return clean_text, CleanMap(
        clean_text=clean_text,
        original_text=paragraph.text,
        clean_to_original=clean_to_original,
        original_to_clean=original_to_clean,
    )


def clean_for_ner(preprocess_result: PreprocessResult) -> list[CleanResult]:
    """
    Run Stage 0.5: Clean all paragraphs for NER.

    Input: PreprocessResult from Stage 0
    Output: List of CleanResult (one per chapter)

    The original PreprocessResult is UNCHANGED and should be used for Stages 2+.
    """
    results: list[CleanResult] = []

    for chapter in preprocess_result.chapters:
        clean_paragraphs = []
        paragraph_maps = []

        for para in chapter.paragraphs:
            clean_text, pmap = clean_paragraph(para)
            clean_paragraphs.append(clean_text)
            paragraph_maps.append(pmap)

        results.append(CleanResult(
            chapter_index=chapter.index,
            clean_paragraphs=clean_paragraphs,
            paragraph_maps=paragraph_maps,
        ))

    return results


def map_clean_to_original(
    clean_result: CleanResult,
    chapter_idx: int,
    para_idx: int,
    clean_start: int,
    clean_end: int,
) -> tuple[int, int]:
    """
    Map character offsets from cleaned text back to original text.

    Args:
        clean_result: Output from clean_for_ner()
        chapter_idx: Chapter index
        para_idx: Paragraph index within chapter
        clean_start: Start offset in cleaned text
        clean_end: End offset in cleaned text

    Returns:
        (original_start, original_end) in original paragraph text
    """
    pmap = clean_result.paragraph_maps[para_idx]

    # Clamp to valid range
    clean_start = max(0, min(clean_start, len(pmap.clean_to_original) - 1))
    clean_end = max(0, min(clean_end, len(pmap.clean_to_original) - 1))

    orig_start = pmap.clean_to_original[clean_start]
    orig_end = pmap.clean_to_original[clean_end]

    # If mapping failed, fall back to same offset
    if orig_start == -1:
        orig_start = clean_start
    if orig_end == -1:
        orig_end = clean_end

    return orig_start, orig_end


if __name__ == "__main__":
    # Quick test
    test_cases = [
        "Lin Feng stood in the sect courtyard.",
        '"I will win," Emilia-tan said.',
        "He called it a \"necessary evil\" and left.",
        "The elder's blade gleamed. Young Master Lin smiled.",
        "Emilia-tan's heart raced. Subaru-kun's blade.",
        "“Hello,” he said. ‘Good.’",
        "The forest at night was dangerous...",
        "Ran of Hoa-Trinh.",
    ]

    for text in test_cases:
        clean, _, _ = _clean_text(text)
        print(f"Original: {text}")
        print(f"Cleaned:  {clean}")
        print()