"""Text-only global alignment with bounded 1:N / N:1 line grouping.

Labels are deliberately excluded from matching. Word normalization ignores case,
punctuation and recognized Ren'Py display tags; interpolation text is preserved.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
import re
import unicodedata

from rapidfuzz.fuzz import ratio

from src.schema import ScriptLine, VNScript


_DISPLAY_TAG = re.compile(
    r"\{/?(?:i|b|u|s|color|alpha|size|font|outlinecolor|plain|rb|rt|a|cps|k|w|p|nw|fast|done)"
    r"(?:=[^{}]*)?\}", re.IGNORECASE,
)
_WORD = re.compile(r"\w+(?:'\w+)*", re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", text).replace("’", "'").casefold()
    return tuple(_WORD.findall(_DISPLAY_TAG.sub("", text)))


@dataclass(frozen=True)
class AlignmentConfig:
    min_similarity: float = .75
    max_group: int = 3
    max_cells: int = 1_000_000

    def __post_init__(self):
        if not math.isfinite(self.min_similarity) or not 0 < self.min_similarity <= 1:
            raise ValueError("min_similarity must be finite and in (0, 1]")
        if type(self.max_group) is not int or not 1 <= self.max_group <= 10:
            raise ValueError("max_group must be an integer in [1, 10]")
        if type(self.max_cells) is not int or self.max_cells < 1:
            raise ValueError("max_cells must be a positive integer")


@dataclass(frozen=True)
class FlatLine:
    index: int
    event_index: int
    scenario_index: int
    line: ScriptLine
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class AlignmentGroup:
    predicted: tuple[int, ...]
    reference: tuple[int, ...]
    similarity: float | None


@dataclass(frozen=True)
class AlignmentResult:
    predicted: tuple[FlatLine, ...]
    reference: tuple[FlatLine, ...]
    groups: tuple[AlignmentGroup, ...]
    config: AlignmentConfig


def flatten_script(script: VNScript) -> tuple[FlatLine, ...]:
    lines = []
    for event_index, event in enumerate(script.events):
        for scenario_index, scenario in enumerate(event.scenarios):
            for line in scenario.lines:
                lines.append(FlatLine(len(lines), event_index, scenario_index,
                                      line, tokenize(line.text)))
    return tuple(lines)


def _group_texts(lines: tuple[FlatLine, ...], limit: int) -> list[dict[int, str]]:
    """For each exclusive end position, cache same-scenario adjacent groups."""
    groups: list[dict[int, str]] = [{}]
    for end in range(1, len(lines) + 1):
        texts = {}
        last = lines[end - 1]
        tokens: tuple[str, ...] = ()
        for count in range(1, min(limit, end) + 1):
            first = lines[end - count]
            if (first.event_index, first.scenario_index) != (last.event_index, last.scenario_index):
                break
            # Do not absorb empty lines into a successful content match.
            if not first.tokens:
                break
            tokens = first.tokens + tokens
            texts[count] = " ".join(tokens)
        groups.append(texts)
    return groups


def align_scripts(predicted: VNScript, reference: VNScript,
                  config: AlignmentConfig | None = None) -> AlignmentResult:
    config = config or AlignmentConfig()
    pred, ref = flatten_script(predicted), flatten_script(reference)
    n, m = len(pred), len(ref)
    if (n + 1) * (m + 1) > config.max_cells:
        raise ValueError(
            f"Alignment cell budget exceeded: {(n + 1) * (m + 1):,} cells required, "
            f"limit {config.max_cells:,}. Evaluate smaller passages or increase --max-cells."
        )
    ptexts, rtexts = _group_texts(pred, config.max_group), _group_texts(ref, config.max_group)
    scores = [array("d", [0.0]) * (m + 1) for _ in range(n + 1)]
    # Encoded (predicted count, reference count); counts <=10 fit in one byte.
    base = config.max_group + 1
    moves = [bytearray(m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        scores[i][0], moves[i][0] = -float(i), base
    for j in range(1, m + 1):
        scores[0][j], moves[0][j] = -float(j), 1
    shapes = [(1, 1)] + [(a, 1) for a in range(2, base)] + [(1, b) for b in range(2, base)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, move = scores[i - 1][j] - 1, base
            if scores[i][j - 1] - 1 > best:
                best, move = scores[i][j - 1] - 1, 1
            for a, b in shapes:
                if a not in ptexts[i] or b not in rtexts[j]:
                    continue
                similarity = ratio(ptexts[i][a], rtexts[j][b]) / 100
                if similarity < config.min_similarity:
                    continue
                reward = (2 * similarity - 1) * (a + b) - .1 * (a + b - 2)
                value = scores[i - a][j - b] + reward
                if value > best:
                    best, move = value, a * base + b
            scores[i][j], moves[i][j] = best, move

    groups = []
    i, j = n, m
    while i or j:
        a, b = divmod(moves[i][j], base)
        similarity = ratio(ptexts[i][a], rtexts[j][b]) / 100 if a and b else None
        groups.append(AlignmentGroup(tuple(range(i - a, i)), tuple(range(j - b, j)), similarity))
        i, j = i - a, j - b
    return AlignmentResult(pred, ref, tuple(reversed(groups)), config)
