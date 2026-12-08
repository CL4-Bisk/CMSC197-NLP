"""Pipeline 1 v2, Stage 1: Character Inventory.

Extracts all characters from Corpus A (chapters + paragraphs).
No speaker attribution — that's Stage 4.
"""
from __future__ import annotations

import hashlib
import re
from typing import Literal, Optional

from rapidfuzz import fuzz

from src.converter.config import CharacterConfig, NarratorConfig
from src.converter.constants import (
    DEFAULT_ROLE_PATTERNS,
    DEFAULT_TITLE_PREFIXES,
    TITLE_PREFIXES_WITH_PERIODS,
    NICKNAME_SUFFIXES,
    POS_FALSE_POSITIVES,
    PERSON_LABELS,
    PERSON_DEPS,
    COMMON_CHINESE_SURNAMES,
    COMPOUND_CHINESE_SURNAMES,
    PRONOUNS,
)
from src.converter.models import (
    Chapter,
    Paragraph,
    Mention,
    Character,
    CharacterInventory,
    PreprocessResult,
)
from src.converter.quotes import (
    build_quote_mask,
    count_first_person_outside_quotes,
    count_i_speech_tags_outside_quotes,
    count_tokens_outside_quotes,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _stable_id(name: str) -> str:
    return "char_" + hashlib.md5(name.lower().encode()).hexdigest()[:8]


def _strip_titles(name: str, prefixes: tuple[str, ...]) -> str:
    result = name.strip()
    lower = result.lower()
    # Strip leading possessives: 's, ’s, 's, ’s
    if re.match(r"^['’]s\s+", lower):
        result = re.sub(r"^['’]s\s+", "", result)
        lower = result.lower()
    for prefix in sorted(prefixes, key=len, reverse=True):
        if lower.startswith(prefix + " "):
            # Special handling for "the": only strip if it's clearly an article
            # before a full name (at least 2 tokens remaining), not a title like "The Doctor"
            if prefix == "the":
                remaining = result[len(prefix) + 1:].strip()
                if len(remaining.split()) < 2:
                    # Not a full name after "the" - likely a title like "The Doctor"
                    continue
            return result[len(prefix) + 1:].strip()
        if lower == prefix:
            return ""
    return result


def _normalize_for_matching(name: str, prefixes: tuple[str, ...]) -> str:
    stripped = _strip_titles(name, prefixes)
    stripped = _strip_nickname_suffixes(stripped)
    # Strip possessives: 's, ’s, 's, ’s (both straight and curly apostrophes)
    stripped = re.sub(r"['’]s\b", "", stripped, flags=re.IGNORECASE)
    # Also handle standalone possessive apostrophes at end
    stripped = re.sub(r"['’]\b", "", stripped)
    return re.sub(r"[^\w\s]", "", stripped).lower().strip()


def _strip_nickname_suffixes(name: str) -> str:
    """Strip Japanese nickname suffixes: Emilia-tan -> Emilia"""
    lower = name.lower()
    for suffix in NICKNAME_SUFFIXES:
        # Handle hyphenated: Emilia-tan
        if lower.endswith("-" + suffix):
            return name[:-(len(suffix) + 1)]
        # Handle direct: Emiliatan (less common)
        if lower.endswith(suffix) and len(name) > len(suffix) + 1:
            return name[:-len(suffix)]
        # Handle possessive after suffix: Emilia-tan's / Emilia-tan’s
        for apos in ("'s", "’s"):
            if lower.endswith("-" + suffix + apos):
                return name[:-(len(suffix) + 1 + len(apos))]
            if lower.endswith(suffix + apos) and len(name) > len(suffix) + len(apos) + 1:
                return name[:-(len(suffix) + len(apos))]
    return name


def _is_pronoun(text: str) -> bool:
    """Backward compatibility wrapper for tests."""
    return text.lower() in PRONOUNS


def _is_likely_name(token_text: str) -> bool:
    """Heuristic: does this token look like a person's name?"""
    t = token_text.strip()
    if not t:
        return False
    tl = t.lower()
    if tl in POS_FALSE_POSITIVES:
        return False
    # Must start with capital letter
    if not t[0].isupper():
        return False
    # Not all caps (acronym) unless it's a known name pattern
    if t.isupper() and len(t) > 2:
        return False
    # Skip single char
    if len(t) <= 1:
        return False
    # Skip if contains digits or special chars (except apostrophe, hyphen)
    if any(c.isdigit() for c in t):
        return False
    if any(c in t for c in "!@#$%^&*()+=[]{}|;:,.<>?/"):
        return False
    # Skip Japanese quote artifacts
    if t.startswith("「") or t.startswith("『") or t.startswith("《") or t.startswith("〈"):
        return False
    return True

def _load_spacy_ner(model: Literal["en_core_web_trf", "en_core_web_sm"] = "en_core_web_sm"):
    import spacy
    try:
        return spacy.load(model)
    except OSError:
        raise RuntimeError(
            f"spaCy model '{model}' not found. Run: python -m spacy download {model}"
        )


def _extract_entities_from_chapter(
    chapter: Chapter,
    nlp,
    prefixes: tuple[str, ...],
) -> list[Mention]:
    """Pass 1a: NER-based extraction (PERSON/PER entities only).

    Filters out ORG, GPE, LOC, and other non-person entity types.
    """
    mentions: list[Mention] = []

    full_text = "\n\n".join(p.text for p in chapter.paragraphs)
    doc = nlp(full_text)

    char_to_para = {}
    char_offset = 0
    for pi, para in enumerate(chapter.paragraphs):
        for _ in para.text:
            char_to_para[char_offset] = pi
            char_offset += 1
        char_offset += 2

    for ent in doc.ents:
        # Only accept PERSON/PER labels
        if ent.label_ not in PERSON_LABELS:
            continue
        # Additional filter: reject entities that spaCy tagged as ORG/GPE/LOC
        # even if they somehow got PERSON label (defense in depth)
        if ent.label_ in {"ORG", "GPE", "LOC", "FAC", "EVENT", "PRODUCT", "WORK_OF_ART", "LAW", "LANGUAGE"}:
            continue
        start_para = char_to_para.get(ent.start_char)
        end_para = char_to_para.get(ent.end_char - 1)
        if start_para is None or end_para is None:
            continue
        para_idx = start_para
        para = chapter.paragraphs[para_idx]

        para_start_offset = sum(len(p.text) + 2 for p in chapter.paragraphs[:para_idx])
        ent_start_in_para = ent.start_char - para_start_offset
        ent_end_in_para = ent.end_char - para_start_offset

        ent_start_in_para = max(0, min(ent_start_in_para, len(para.text)))
        ent_end_in_para = max(0, min(ent_end_in_para, len(para.text)))

        # Strip titles from entity text to get canonical name
        # e.g., "The Marion Wheeler" -> "Marion Wheeler"
        ent_text = _strip_titles(_strip_nickname_suffixes(ent.text), prefixes)

        mentions.append(Mention(
            text=ent.text,  # Keep original text for mention
            chapter=chapter.index,
            paragraph=para.index,
            line_idx=0,
            char_start=ent_start_in_para,
            char_end=ent_end_in_para,
            is_pronoun=False,
        ))

    return mentions


def _extract_proper_nouns_from_chapter(
    chapter: Chapter,
    nlp,
    prefixes: tuple[str, ...],
) -> list[Mention]:
    """Pass 1b: POS-based extraction (PROPN with person-like dependencies).

    Catches names like 'Subaru' that NER tags as ORG but appear as nsubj/dobj.
    """
    mentions: list[Mention] = []

    full_text = "\n\n".join(p.text for p in chapter.paragraphs)
    doc = nlp(full_text)

    char_to_para = {}
    char_offset = 0
    for pi, para in enumerate(chapter.paragraphs):
        for _ in para.text:
            char_to_para[char_offset] = pi
            char_offset += 1
        char_offset += 2

    for token in doc:
        # Must be proper noun, not a pronoun, with person-like dependency
        if token.pos_ != "PROPN":
            continue
        if token.dep_ not in PERSON_DEPS:
            continue
        # Skip if already captured by NER (PERSON entities)
        if any(ent.start <= token.idx < ent.end for ent in doc.ents if ent.label_ in PERSON_LABELS):
            continue
        # Skip if part of a non-person entity (ORG, GPE, LOC, etc.)
        # This catches tokens like "Division" in "the Division" which is ORG
        if any(ent.start <= token.idx < ent.end for ent in doc.ents
               if ent.label_ not in PERSON_LABELS):
            continue
        # Heuristic: does this look like a name?
        if not _is_likely_name(token.text):
            continue

        start_para = char_to_para.get(token.idx)
        end_para = char_to_para.get(token.idx + len(token.text) - 1)
        if start_para is None or end_para is None:
            continue
        para_idx = start_para
        para = chapter.paragraphs[para_idx]

        para_start_offset = sum(len(p.text) + 2 for p in chapter.paragraphs[:para_idx])
        token_start_in_para = token.idx - para_start_offset
        token_end_in_para = token.idx + len(token.text) - para_start_offset

        token_start_in_para = max(0, min(token_start_in_para, len(para.text)))
        token_end_in_para = max(0, min(token_end_in_para, len(para.text)))

        mentions.append(Mention(
            text=token.text,
            chapter=chapter.index,
            paragraph=para.index,
            line_idx=0,
            char_start=token_start_in_para,
            char_end=token_end_in_para,
            is_pronoun=False,
        ))

    return mentions


# --------------------------------------------------------------------------- #
# Coreference (fastcoref)
# --------------------------------------------------------------------------- #

def _load_fastcoref(model_name: str = "fastcoref"):
    try:
        import fastcoref
        import fastcoref.coref_models.modeling_fcoref as mf

        # Monkey-patch for transformers 5.x compatibility
        # FCorefModel inherits from BertPreTrainedModel which has _tied_weights_keys
        # but transformers 5.x expects all_tied_weights_keys
        @property
        def all_tied_weights_keys(self):
            twk = getattr(self, '_tied_weights_keys', None)
            if twk is None:
                return {}
            if isinstance(twk, set):
                return {k: None for k in twk}
            return twk

        mf.FCorefModel.all_tied_weights_keys = all_tied_weights_keys

        return fastcoref.LingMessCoref() if model_name == "lingmess" else fastcoref.FCoref()
    except ImportError:
        return None
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Chunked Coreference Resolution
# --------------------------------------------------------------------------- #

# Chunking config for large texts
_COREF_CHUNK_TOKENS = 400    # Max tokens per chunk (model limit 512)
_COREF_CHUNK_OVERLAP = 100   # Overlap tokens to catch cross-boundary refs
_COREF_CHUNK_THRESHOLD = 2000  # Char threshold to trigger chunking


def _split_text_into_chunks(text: str, max_tokens: int = _COREF_CHUNK_TOKENS, overlap: int = _COREF_CHUNK_OVERLAP) -> list[tuple[str, int]]:
    """
    Split text into overlapping chunks by character count (approximate tokens).
    Returns list of (chunk_text, offset_in_original).
    Rough approximation: 1 token ≈ 4 chars for English.
    """
    max_chars = max_tokens * 4
    overlap_chars = overlap * 4

    if len(text) <= max_chars:
        return [(text, 0)]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end within last 200 chars
            search_start = max(start + max_chars - 200, start)
            sentence_end = max(
                text.rfind('. ', search_start, end),
                text.rfind('? ', search_start, end),
                text.rfind('! ', search_start, end),
                text.rfind('.\n', search_start, end),
            )
            if sentence_end > start:
                end = sentence_end + 1

        chunk_text = text[start:end]
        chunks.append((chunk_text, start))

        if end >= len(text):
            break
        start = end - overlap_chars
        if start < 0:
            start = 0

    return chunks


def _resolve_coreferences_chunked(
    text: str,
    chapters: list[Chapter],
    ch_idx: int,
    characters: list[Character],
    coref_model,
    prefixes: tuple[str, ...],
) -> list[Mention]:
    """
    Process coreference resolution on chunked text.
    Simpler approach: process each chunk independently, extract pronoun resolutions,
    map back to original coordinates, and deduplicate.
    """
    if not text.strip():
        return []

    chunks = _split_text_into_chunks(text)
    if len(chunks) == 1:
        # Fall through to single-chunk processing
        return []

    new_mentions: list[Mention] = []
    seen_mentions = set()  # (chapter, paragraph, char_start, char_end) for deduplication

    # Build character lookup for antecedent matching
    char_lookup = {}
    for char in characters:
        for alias in char.aliases:
            key = _normalize_for_matching(alias, prefixes)
            if key:
                char_lookup[key] = char

    for chunk_text, offset in chunks:
        try:
            preds = coref_model.predict(texts=[chunk_text])
            result = preds[0]
            clusters = result.clusters
            char_map = result.char_map
            chunk_full_text = result.text
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Coref failed for chunk at offset {offset}: {e}")
            continue

        # Process each cluster in this chunk
        for cluster in clusters:
            # Find antecedent (non-pronoun) in this cluster
            antecedent_text = None
            for token_start, token_end in cluster:
                mapping = char_map.get((token_start, token_end))
                if mapping is None:
                    continue
                sent_idx, (char_start, char_end) = mapping
                span_text = chunk_full_text[char_start:char_end]
                if span_text.lower() not in PRONOUNS:
                    if antecedent_text is None or len(span_text) > len(antecedent_text):
                        antecedent_text = span_text

            if antecedent_text is None:
                continue

            # Match antecedent to known character
            ant_key = _normalize_for_matching(antecedent_text, prefixes)
            target_char = char_lookup.get(ant_key)
            if target_char is None:
                continue

            # Add pronoun mentions from this cluster
            for token_start, token_end in cluster:
                mapping = char_map.get((token_start, token_end))
                if mapping is None:
                    continue
                sent_idx, (char_start, char_end) = mapping
                span_text = chunk_full_text[char_start:char_end]
                if span_text.lower() not in PRONOUNS:
                    continue

                # Convert to full text coordinates
                full_char_start = offset + char_start
                full_char_end = offset + char_end
                if full_char_end > len(text):
                    continue

                # Find which paragraph this falls in
                char_offset = 0
                para = None
                for pi, p in enumerate(chapters[ch_idx - 1].paragraphs):
                    if full_char_start >= char_offset and full_char_start < char_offset + len(p.text):
                        para = p
                        break
                    char_offset += len(p.text) + 2

                if para is None:
                    # Could not locate paragraph, skip
                    continue

                mention_start = full_char_start - char_offset
                mention_end = full_char_end - char_offset

                # Deduplicate by position
                key = (ch_idx, para.index, mention_start, mention_end)
                if key in seen_mentions:
                    continue
                seen_mentions.add(key)

                new_mentions.append(Mention(
                    text=span_text,
                    chapter=ch_idx,
                    paragraph=para.index,
                    line_idx=0,
                    char_start=max(0, mention_start),
                    char_end=min(len(para.text), mention_end),
                    is_pronoun=True,
                    resolved_to=target_char.id,
                ))

    return new_mentions


def _resolve_coreferences(
    chapters: list[Chapter],
    characters: list[Character],
    coref_model,
    prefixes: tuple[str, ...],
) -> list[Mention]:
    if coref_model is None:
        return []

    chapter_texts = {}
    for ch in chapters:
        chapter_texts[ch.index] = "\n\n".join(p.text for p in ch.paragraphs)

    new_mentions: list[Mention] = []

    for ch_idx, text in chapter_texts.items():
        if not text.strip():
            continue

        # Use chunked processing for long texts
        if len(text) > _COREF_CHUNK_THRESHOLD:
            chunked_mentions = _resolve_coreferences_chunked(
                text, chapters, ch_idx, characters, coref_model, prefixes
            )
            new_mentions.extend(chunked_mentions)
            # Still run single-chunk for any remaining (shouldn't happen but safe)
            # Fall through to single-chunk processing below
        else:
            try:
                preds = coref_model.predict(texts=[text])
                result = preds[0]
                clusters = result.clusters
                char_map = result.char_map  # maps (token_start, token_end) -> (sentence_idx, (char_start, char_end))
                full_text = result.text
            except Exception:
                continue

            for cluster in clusters:
                # Find antecedent (non-pronoun mention) in cluster
                antecedent_text = None
                antecedent_span = None
                for token_start, token_end in cluster:
                    mapping = char_map.get((token_start, token_end))
                    if mapping is None:
                        continue
                    sent_idx, (char_start, char_end) = mapping
                    span_text = full_text[char_start:char_end]
                    if span_text.lower() not in PRONOUNS:
                        if antecedent_text is None or len(span_text) > len(antecedent_text):
                            antecedent_text = span_text
                            antecedent_span = (char_start, char_end)

                if antecedent_text is None:
                    continue

                # Match antecedent to known character
                ant_key = _normalize_for_matching(antecedent_text, prefixes)
                target_char = None
                for char in characters:
                    for alias in char.aliases:
                        if _normalize_for_matching(alias, prefixes) == ant_key:
                            target_char = char
                            break
                    if target_char:
                        break

                if target_char is None:
                    continue

                # Add pronoun mentions from this cluster
                for token_start, token_end in cluster:
                    mapping = char_map.get((token_start, token_end))
                    if mapping is None:
                        continue
                    sent_idx, (char_start, char_end) = mapping
                    span_text = full_text[char_start:char_end]
                    if span_text.lower() in PRONOUNS:
                        # Find which paragraph this character offset falls in
                        char_offset = 0
                        para_idx = 0
                        for pi, para in enumerate(chapters[ch_idx - 1].paragraphs):
                            if char_start >= char_offset and char_start < char_offset + len(para.text):
                                para_idx = pi
                                break
                            char_offset += len(para.text) + 2

                        para = chapters[ch_idx - 1].paragraphs[para_idx]
                        mention_start = char_start - char_offset
                        mention_end = char_end - char_offset

                        new_mentions.append(Mention(
                            text=span_text,
                            chapter=ch_idx,
                            paragraph=para.index,
                            line_idx=0,
                            char_start=max(0, mention_start),
                            char_end=min(len(para.text), mention_end),
                            is_pronoun=True,
                            resolved_to=target_char.id,
                        ))

    return new_mentions


# --------------------------------------------------------------------------- #
# Role Extraction
# --------------------------------------------------------------------------- #

def _extract_role_mentions(
    chapters: list[Chapter],
    patterns: tuple[str, ...],
) -> list[Mention]:
    compiled = [re.compile(p, re.I) for p in patterns]
    mentions: list[Mention] = []

    for ch in chapters:
        for para in ch.paragraphs:
            if "“" in para.text or "”" in para.text or '"' in para.text:
                continue

            for pattern in compiled:
                for match in pattern.finditer(para.text):
                    mentions.append(Mention(
                        text=match.group(0),
                        chapter=ch.index,
                        paragraph=para.index,
                        line_idx=0,
                        char_start=match.start(),
                        char_end=match.end(),
                        is_pronoun=False,
                    ))

    return mentions


# --------------------------------------------------------------------------- #
# Alias Clustering
# --------------------------------------------------------------------------- #

def _detect_name_convention(name: str, prefixes: tuple[str, ...]) -> str:
    """
    Detect name convention from the full name (before title stripping).
    Returns: "western" (Given Surname), "chinese" (Surname Given), or "unknown"
    """
    stripped = _strip_titles(name, prefixes)
    parts = stripped.split()
    if len(parts) < 2:
        return "unknown"

    # If the name has a title prefix, the remaining parts indicate convention
    # But we already stripped titles, so check the parts directly
    # Western: "Jim Falcon" -> ["Jim", "Falcon"] (Given Surname)
    # Chinese: "Lin Feng" -> ["Lin", "Feng"] (Surname Given)
    # Heuristic: if first part is a common Chinese surname (1-2 chars), likely Chinese
    # This is imperfect but works for most cases

    first = parts[0].lower()
    last = parts[-1].lower()

    if first in COMMON_CHINESE_SURNAMES or first in COMPOUND_CHINESE_SURNAMES:
        return "chinese"

    # Default to Western convention
    return "western"


def _build_character_dictionary(characters: list[Character], prefixes: tuple[str, ...]) -> dict[str, Character]:
    """
    Build a lookup dictionary from all known character names (canonical + aliases).
    Returns: normalized_name -> Character
    """
    char_dict = {}
    for char in characters:
        # Add canonical name
        key = _normalize_for_matching(char.canonical_name, prefixes)
        if key:
            char_dict[key] = char
        # Add all aliases
        for alias in char.aliases:
            key = _normalize_for_matching(alias, prefixes)
            if key:
                char_dict[key] = char
    return char_dict


def _match_by_affix_decomposition(
    name: str,
    char_dict: dict[str, Character],
    prefixes: tuple[str, ...],
    nickname_suffixes: tuple[str, ...],
) -> Character | None:
    """
    Two-pass matching: check if `name` can be decomposed into prefix + known_name
    or known_name + suffix, where known_name is in the character dictionary.

    This catches: "Young Master Lin" -> "lin" (prefix "young master")
                  "Emilia-tan" -> "emilia" (suffix "tan")
                  "Mr. Smith" -> "smith" (prefix "mr.")
    """
    # Normalize the input name
    normalized = _normalize_for_matching(name, prefixes)
    if normalized in char_dict:
        return char_dict[normalized]

    # Try stripping title prefixes (already done in normalize, but check explicitly)
    stripped = _strip_titles(name, prefixes)
    stripped_norm = _normalize_for_matching(stripped, prefixes)
    if stripped_norm in char_dict:
        return char_dict[stripped_norm]

    # Try stripping nickname suffixes
    stripped2 = _strip_nickname_suffixes(stripped)
    stripped2_norm = _normalize_for_matching(stripped2, prefixes)
    if stripped2_norm in char_dict:
        return char_dict[stripped2_norm]

    # Try both: strip titles then suffixes
    stripped3 = _strip_nickname_suffixes(_strip_titles(name, prefixes))
    stripped3_norm = _normalize_for_matching(stripped3, prefixes)
    if stripped3_norm in char_dict:
        return char_dict[stripped3_norm]

    return None


def _can_merge_names(name1: str, name2: str, prefixes: tuple[str, ...], threshold: int) -> bool:
    """
    Determine if two names can be merged, considering name conventions.
    """
    # Get stripped forms (without titles)
    stripped1 = _strip_titles(name1, prefixes)
    stripped2 = _strip_titles(name2, prefixes)

    parts1 = stripped1.split()
    parts2 = stripped2.split()

    # Case 1: Both multi-token -> use fuzzy matching
    if len(parts1) >= 2 and len(parts2) >= 2:
        key1 = _normalize_for_matching(name1, prefixes)
        key2 = _normalize_for_matching(name2, prefixes)
        return fuzz.ratio(key1, key2) >= threshold

    # Case 2: One single token, one multi-token
    # Check if single token is given name (Western) or surname (Chinese)
    if len(parts1) == 1 and len(parts2) >= 2:
        single = parts1[0].lower()
        convention2 = _detect_name_convention(name2, prefixes)

        if convention2 == "western":
            # Western: match EITHER given name (first) OR surname (last)
            # e.g., "Wheeler" matches "Marion Wheeler" (surname)
            # e.g., "Jim" matches "Jim Falcon" (given name)
            return single == parts2[0].lower() or single == parts2[-1].lower()
        elif convention2 == "chinese":
            # Chinese: "Lin Feng" -> single "lin" is surname, DON'T match
            return False

    if len(parts2) == 1 and len(parts1) >= 2:
        single = parts2[0].lower()
        convention1 = _detect_name_convention(name1, prefixes)

        if convention1 == "western":
            # Western: match EITHER given name (first) OR surname (last)
            return single == parts1[0].lower() or single == parts1[-1].lower()
        elif convention1 == "chinese":
            return False

    # Case 3: Both single token -> only match if identical
    if len(parts1) == 1 and len(parts2) == 1:
        return parts1[0].lower() == parts2[0].lower()

    # Case 4: One single, one multi but single didn't match first/last token
    # Fall back to fuzzy for edge cases (nicknames, etc.)
    key1 = _normalize_for_matching(name1, prefixes)
    key2 = _normalize_for_matching(name2, prefixes)
    return fuzz.ratio(key1, key2) >= threshold


def _cluster_aliases(
    characters: list[Character],
    threshold: int,
    prefixes: tuple[str, ...],
) -> list[Character]:
    if not characters:
        return characters

    # Two-pass approach:
    # 1. Build character dictionary from canonical names
    # 2. For each character, try affix decomposition matching first
    # 3. Fall back to convention-aware fuzzy matching

    used = [False] * len(characters)
    merged: list[Character] = []

    for i, char in enumerate(characters):
        if used[i]:
            continue
        used[i] = True
        cluster = [char]

        # Build dictionary from already-clustered characters (progressive)
        char_dict = {}
        for c in cluster:
            key = _normalize_for_matching(c.canonical_name, prefixes)
            if key:
                char_dict[key] = c
            for alias in c.aliases:
                key = _normalize_for_matching(alias, prefixes)
                if key:
                    char_dict[key] = c

        for j in range(i + 1, len(characters)):
            if used[j]:
                continue
            candidate = characters[j]

            # Try two-pass matching: affix decomposition first
            match = _match_by_affix_decomposition(
                candidate.canonical_name, char_dict, prefixes, NICKNAME_SUFFIXES
            )
            if match is not None:
                used[j] = True
                cluster.append(candidate)
                # Update dictionary with new character's aliases
                key = _normalize_for_matching(candidate.canonical_name, prefixes)
                if key:
                    char_dict[key] = candidate
                for alias in candidate.aliases:
                    key = _normalize_for_matching(alias, prefixes)
                    if key:
                        char_dict[key] = candidate
                continue

            # Fall back to convention-aware matching
            if _can_merge_names(char.canonical_name, candidate.canonical_name, prefixes, threshold):
                used[j] = True
                cluster.append(candidate)
                # Update dictionary
                key = _normalize_for_matching(candidate.canonical_name, prefixes)
                if key:
                    char_dict[key] = candidate
                for alias in candidate.aliases:
                    key = _normalize_for_matching(alias, prefixes)
                    if key:
                        char_dict[key] = candidate

        all_names = []
        for c in cluster:
            all_names.extend([m.text for m in c.mentions if not m.is_pronoun])
        if not all_names:
            canonical = max(cluster, key=lambda c: len(c.canonical_name)).canonical_name
        else:
            # Prefer the most complete form: most tokens, then longest length
            # But penalize forms with possessives, titles, or nickname suffixes
            stripped_forms = [_strip_titles(_strip_nickname_suffixes(n), prefixes) for n in all_names]
            # Score: (token_count, character_length, -has_possessive, -has_title, -has_suffix)
            def score_form(form: str) -> tuple[int, int, int, int, int]:
                parts = form.split()
                has_possessive = 1 if re.search(r"['’]s\b", form, re.IGNORECASE) else 0
                has_title = 1 if any(form.lower().startswith(p + " ") for p in prefixes) else 0
                has_suffix = 1 if any(form.lower().endswith("-" + s) or form.lower().endswith(s)
                                     for s in NICKNAME_SUFFIXES) else 0
                return (len(parts), len(form), -has_possessive, -has_title, -has_suffix)
            # Score each original name (score_form expects original name to check possessives/suffixes)
            def score_form(form: str) -> tuple[int, int, int, int, int, int, int]:
                # Strip leading possessives for token counting
                form_stripped = re.sub(r"^['’]s\s+", "", form)
                parts = form_stripped.split()
                has_possessive = 1 if re.search(r"['’]s\b", form, re.IGNORECASE) else 0
                has_leading_possessive = 1 if re.match(r"^['’]s\s+", form) else 0
                has_title = 1 if any(form.lower().startswith(p + " ") for p in prefixes) else 0
                has_suffix = 1 if any(form.lower().endswith("-" + s) or form.lower().endswith(s)
                                     for s in NICKNAME_SUFFIXES) else 0
                # Score: (token_count, -char_length, -has_leading_possessive, -has_possessive, -has_title, -has_suffix)
                # Negative length = shorter is better
                return (len(parts), -len(form), -has_leading_possessive, -has_possessive, -has_title, -has_suffix)

            canonical = max(all_names, key=score_form)

        merged_char = Character(
            id=_stable_id(canonical),
            canonical_name=canonical,
            display_name=canonical,
            speaker_label=canonical,
            kind=cluster[0].kind,
            first_person=cluster[0].first_person,
        )
        for c in cluster:
            merged_char.mentions.extend(c.mentions)
            for alias in c.aliases:
                if alias not in merged_char.aliases:
                    merged_char.aliases.append(alias)
        merged.append(merged_char)

    return merged


def _clean_alias(alias: str, prefixes: tuple[str, ...]) -> str:
    """Clean trailing punctuation from aliases (――, 's, ’s, etc.)."""
    # Strip leading possessives: 's, ’s
    alias = re.sub(r"^['’]s\s+", "", alias)
    # Strip trailing possessives: 's, ’s
    alias = re.sub(r"['’]s\b", "", alias, flags=re.IGNORECASE)
    # Strip trailing punctuation: ――, -, ', ’, .
    alias = re.sub(r"[―\-'’\.]+$", "", alias)
    # Strip titles
    alias = _strip_titles(alias, prefixes)
    # Strip nickname suffixes
    alias = _strip_nickname_suffixes(alias)
    return alias.strip()


def _add_surname_aliases(
    characters: list[Character],
    prefixes: tuple[str, ...],
) -> list[Character]:
    """
    Post-processing: merge single-token surname mentions into full-name characters.

    For Western names: "Wheeler" -> "Marion Wheeler" (last token matches)
    For Chinese names: we DO NOT merge "Lin" with "Lin Feng" because it's ambiguous
    (could be Lin Yue, Lin Wei, etc.).

    Also cleans aliases of trailing punctuation (――, 's, etc.).
    """
    # Build maps: surname -> list of characters (Western only)
    western_surname_map: dict[str, list[Character]] = {}

    for char in characters:
        stripped = _strip_titles(_strip_nickname_suffixes(char.canonical_name), prefixes)
        parts = stripped.split()
        if len(parts) >= 2:
            convention = _detect_name_convention(char.canonical_name, prefixes)
            if convention == "western":
                surname = parts[-1].lower()
                western_surname_map.setdefault(surname, []).append(char)

    # First, clean all aliases
    for char in characters:
        cleaned_aliases = []
        for alias in char.aliases:
            cleaned = _clean_alias(alias, prefixes)
            if cleaned and cleaned not in cleaned_aliases:
                cleaned_aliases.append(cleaned)
        char.aliases = cleaned_aliases

    # Process single-token characters (surname-only)
    for char in characters:
        stripped = _strip_titles(_strip_nickname_suffixes(char.canonical_name), prefixes)
        parts = stripped.split()
        if len(parts) == 1 and not char.kind == "role":
            token = parts[0].lower()

            # Try Western surname match only
            if token in western_surname_map:
                matches = western_surname_map[token]
                if len(matches) == 1:
                    # Unique match - add as alias and merge
                    full_char = matches[0]
                    if char.canonical_name not in full_char.aliases:
                        full_char.aliases.append(char.canonical_name)
                    # Merge mentions
                    full_char.mentions.extend(char.mentions)
                    # Mark for removal
                    char.kind = "merged"
                    continue
                elif len(matches) > 1:
                    # Multiple characters share this surname
                    # Merge to the one with the most mentions (likely the main character)
                    matches_sorted = sorted(matches, key=lambda c: c.mention_count(), reverse=True)
                    top = matches_sorted[0]

                    # If the surname-only character has more mentions than the top full-name character,
                    # it's almost certainly the same person (e.g., "Wheeler" 203 > "Marion Wheeler" 79)
                    if char.mention_count() > top.mention_count():
                        full_char = top
                        if char.canonical_name not in full_char.aliases:
                            full_char.aliases.append(char.canonical_name)
                        full_char.mentions.extend(char.mentions)
                        char.kind = "merged"
                        continue

                    # Otherwise, only merge if top has significantly more mentions than second (3x)
                    second = matches_sorted[1] if len(matches_sorted) > 1 else None
                    if second is None or top.mention_count() >= 3 * second.mention_count():
                        full_char = top
                        if char.canonical_name not in full_char.aliases:
                            full_char.aliases.append(char.canonical_name)
                        full_char.mentions.extend(char.mentions)
                        char.kind = "merged"
                        continue

    # Filter out merged characters
    return [c for c in characters if c.kind != "merged"]


# Common non-person words that spaCy transformer model might still mislabel as PERSON
# This is a MINIMAL safety net for known model errors - most cases are handled by
# NER entity label filtering (ORG/GPE/LOC) and POS-based extraction entity span checks.
# We keep this very permissive - downstream stages (speaker attribution) will naturally
# filter out non-characters since they won't have dialogue lines.
_NON_PERSON_WORDS = frozenset({
    # Known transformer model errors
    "keter",      # SCP object class, consistently labeled PERSON
    "god",        # Often labeled PERSON; context-dependent (character vs concept)
})


def _filter_non_person_characters(
    characters: list[Character],
    prefixes: tuple[str, ...],
) -> list[Character]:
    """Filter out characters that are likely organizations, locations, or common nouns."""
    filtered = []
    for char in characters:
        # Never filter out narrator or role characters
        if char.kind in {"narrator", "role"}:
            filtered.append(char)
            continue

        # Clean the canonical name for checking
        stripped = _strip_titles(_strip_nickname_suffixes(char.canonical_name), prefixes)
        normalized = _normalize_for_matching(char.canonical_name, prefixes)

        # Check if the entire normalized name is a known non-person word
        if normalized in _NON_PERSON_WORDS:
            continue

        # Check if all parts of a multi-word name are non-person words
        parts = stripped.split()
        if len(parts) > 1 and all(p.lower() in _NON_PERSON_WORDS for p in parts):
            continue

        # Single-word names that are common nouns
        if len(parts) == 1 and parts[0].lower() in _NON_PERSON_WORDS:
            continue

        # Check aliases too - if all aliases are non-person words, filter
        alias_words = set()
        for alias in char.aliases:
            alias_clean = _clean_alias(alias, prefixes)
            alias_norm = _normalize_for_matching(alias_clean, prefixes)
            if alias_norm:
                alias_words.update(alias_norm.split())

        if alias_words and all(w in _NON_PERSON_WORDS for w in alias_words):
            continue

        filtered.append(char)

    return filtered


# --------------------------------------------------------------------------- #
# Narrator (POV Character) Detection
# --------------------------------------------------------------------------- #

def _extract_narration_text(chapters: list[Chapter]) -> tuple[str, list[tuple[int, int, int]]]:
    """
    Extract all narration text (outside quotes) from chapters.
    Returns: (concatenated_narration_text, list of (chapter_idx, para_idx, char_count))
    """
    narration_parts = []
    para_info = []  # (chapter_idx, para_idx, char_count_before_this_para)
    char_count = 0

    for ch in chapters:
        for para in ch.paragraphs:
            # Get quote mask for this paragraph
            mask = build_quote_mask(para.text)
            # Extract non-quoted text
            narration_chars = [para.text[i] for i in range(len(para.text)) if not mask[i]]
            if narration_chars:
                narration_text = "".join(narration_chars)
                narration_parts.append(narration_text)
                para_info.append((ch.index, para.index, char_count))
                char_count += len(narration_text)

    return "\n\n".join(narration_parts), para_info


def _count_fp_paragraphs(narration_text: str) -> tuple[int, int]:
    """Count narration paragraphs containing first-person pronouns."""
    import re
    fp_pattern = re.compile(r'\b(I|me|my|mine|myself|I\'m|I\'d|I\'ll|I\'ve)\b', re.IGNORECASE)
    paragraphs = narration_text.split("\n\n")
    total = len([p for p in paragraphs if p.strip()])
    with_fp = sum(1 for p in paragraphs if p.strip() and fp_pattern.search(p))
    return with_fp, total


def _identify_pov_character(
    chapters: list[Chapter],
    characters: list[Character],
    method: str = "first_person_pronoun",
    all_mentions: list[Mention] | None = None,
) -> Optional[str]:
    """
    Identify the POV character from mentions in narration.
    Returns character ID or None.
    """
    if not characters:
        return None

    if method == "first_person_pronoun" and all_mentions:
        # Count first-person pronoun mentions resolved to each character
        # The narrator character should have the most "I/me/my" pronouns in narration
        fp_pronoun_counts: dict[str, int] = {}
        for m in all_mentions:
            if m.is_pronoun and m.resolved_to:
                fp_text = m.text.lower()
                if fp_text in {"i", "me", "my", "mine", "myself", "i'm", "i'd", "i'll", "i've"}:
                    fp_pronoun_counts[m.resolved_to] = fp_pronoun_counts.get(m.resolved_to, 0) + 1

        if fp_pronoun_counts:
            return max(fp_pronoun_counts, key=fp_pronoun_counts.get)

    # Fallback: count narration mentions per character (by name)
    mention_counts: dict[str, int] = {}

    for ch in chapters:
        for para in ch.paragraphs:
            mask = build_quote_mask(para.text)
            narration_text = "".join(para.text[i] for i in range(len(para.text)) if not mask[i])

            if not narration_text.strip():
                continue

            for char in characters:
                for alias in char.aliases:
                    if alias.lower() in narration_text.lower():
                        mention_counts[char.id] = mention_counts.get(char.id, 0) + 1

    if not mention_counts:
        return None

    if method == "most_mentioned":
        return max(mention_counts, key=mention_counts.get)
    elif method == "first_mentioned":
        for ch in chapters:
            for para in ch.paragraphs:
                mask = build_quote_mask(para.text)
                narration_text = "".join(para.text[i] for i in range(len(para.text)) if not mask[i])
                if not narration_text.strip():
                    continue
                for char in characters:
                    for alias in char.aliases:
                        if alias.lower() in narration_text.lower():
                            return char.id

    return None


def _detect_narrator(
    chapters: list[Chapter],
    characters: list[Character],
    narrator_cfg: NarratorConfig,
    all_mentions: list[Mention] | None = None,
) -> Optional[str]:
    """
    Detect first-person POV character from NARRATION ONLY.

    Analyzes narration text (outside quotes) for:
    1. First-person pronoun rate per 100 tokens
    2. Ratio of narration paragraphs containing first-person pronouns

    If thresholds met, identifies the POV character from narration mentions
    and returns their character ID (to be marked with is_narrator=True).

    Returns:
        Character ID of POV character, or None if no narrator detected.
    """
    if not narrator_cfg.enabled:
        return None

    if not characters:
        return None

    # Extract narration text only
    narration_text, _ = _extract_narration_text(chapters)

    if not narration_text.strip():
        return None

    # Signal 1: First-person pronoun rate per 100 tokens in narration
    fp_count = count_first_person_outside_quotes(narration_text)
    total_tokens = count_tokens_outside_quotes(narration_text)
    rate_per_100 = (fp_count / total_tokens * 100) if total_tokens > 0 else 0.0
    rate_signal = rate_per_100 >= narrator_cfg.min_fp_rate_per_100

    # Signal 2: Ratio of narration paragraphs with first-person pronouns
    fp_paras, total_paras = _count_fp_paragraphs(narration_text)
    para_ratio = fp_paras / total_paras if total_paras > 0 else 0.0
    para_signal = para_ratio >= narrator_cfg.min_fp_paragraph_ratio

    # Combine signals
    if narrator_cfg.require_both_signals:
        narrator_detected = rate_signal and para_signal
    else:
        narrator_detected = rate_signal or para_signal

    if not narrator_detected:
        return None

    # Identify POV character from narration mentions
    pov_char_id = _identify_pov_character(chapters, characters, narrator_cfg.pov_identification, all_mentions)

    return pov_char_id


# --------------------------------------------------------------------------- #
# Main Pipeline
# --------------------------------------------------------------------------- #

def build_inventory(
    preprocess_result: PreprocessResult,
    config: CharacterConfig | None = None,
) -> CharacterInventory:
    config = config or CharacterConfig()

    chapters = preprocess_result.chapters
    prefixes = config.title_prefixes or TITLE_PREFIXES_WITH_PERIODS
    role_patterns = config.role_patterns or DEFAULT_ROLE_PATTERNS

    # 1. NER + POS - single pass per chapter on ORIGINAL text (better accuracy)
    nlp = _load_spacy_ner("en_core_web_trf" if config.ner_model == "spacy_trf" else "en_core_web_sm")

    all_mentions: list[Mention] = []
    for ch in chapters:
        all_mentions.extend(_extract_entities_from_chapter(ch, nlp, prefixes))
        all_mentions.extend(_extract_proper_nouns_from_chapter(ch, nlp, prefixes))

    # 2. Build initial characters from NER mentions
    char_map: dict[str, Character] = {}
    for mention in all_mentions:
        key = _normalize_for_matching(mention.text, prefixes)
        if not key:
            continue
        if key not in char_map:
            stripped = _strip_titles(mention.text, prefixes)
            canonical = stripped if stripped else mention.text
            char_map[key] = Character(
                id=_stable_id(canonical),
                canonical_name=canonical,
                display_name=canonical,
                speaker_label=canonical,
                kind="named",
            )
        char_map[key].add_mention(mention)

    characters = list(char_map.values())

    # 3. Coreference resolution (optional)
    if config.coref_model != "none":
        coref = _load_fastcoref("lingmess" if config.coref_model == "lingmess" else "fastcoref")
        if coref is not None:
            coref_mentions = _resolve_coreferences(chapters, characters, coref, prefixes)
            for cm in coref_mentions:
                for char in characters:
                    if char.id == cm.resolved_to:
                        char.add_mention(cm)
                        break
                all_mentions.append(cm)

    # 4. Role extraction
    role_mentions = _extract_role_mentions(chapters, role_patterns)
    role_map: dict[str, Character] = {}
    for mention in role_mentions:
        key = _normalize_for_matching(mention.text, prefixes)
        if not key:
            continue
        if key not in role_map:
            role_map[key] = Character(
                id=_stable_id(key),
                canonical_name=key,
                display_name=mention.text,
                speaker_label=mention.text,
                kind="role",
            )
        role_map[key].add_mention(mention)
    characters.extend(role_map.values())
    all_mentions.extend(role_mentions)

    # 5. Alias clustering
    characters = _cluster_aliases(characters, config.fuzzy_threshold, prefixes)

    # 5b. Add surname aliases (post-clustering pass)
    characters = _add_surname_aliases(characters, prefixes)

    # 5c. Filter out likely non-person characters (organizations, locations, common nouns)
    characters = _filter_non_person_characters(characters, prefixes)

    # 6. Narrator detection
    narrator_id = None
    if config.narrator.enabled:
        narrator_id = _detect_narrator(chapters, characters, config.narrator, all_mentions)
        if narrator_id:
            # Mark the existing character as narrator
            for c in characters:
                if c.id == narrator_id:
                    c.is_narrator = True
                    c.first_person = True
                    break

    # 7. Filter by min mentions (but keep narrator even with 0 mentions)
    characters = [
        c for c in characters
        if c.mention_count() >= config.min_mentions_for_character or c.id == narrator_id
    ]

    # 8. Build registry
    registry = {}
    for char in characters:
        for alias in char.aliases:
            registry[alias.lower()] = char
        registry[char.canonical_name.lower()] = char

    # 9. Sort mention index
    mention_index = sorted(all_mentions, key=lambda m: (m.chapter, m.paragraph, m.char_start))

    return CharacterInventory(
        characters=characters,
        narrator_id=narrator_id,
        registry=registry,
        mention_index=mention_index,
    )


if __name__ == "__main__":
    import sys
    from src.converter.preprocess import preprocess

    result = preprocess(sys.argv[1])
    cfg = CharacterConfig(ner_model="spacy_sm")
    inventory = build_inventory(result, cfg)

    print(f"Characters: {len(inventory.characters)}")
    for c in inventory.characters:
        print(f"  {c.id}: {c.canonical_name} ({c.kind}) aliases={c.aliases[:5]} mentions={c.mention_count()}")
    print(f"Narrator: {inventory.narrator_id}")
    print(f"Registry entries: {len(inventory.registry)}")