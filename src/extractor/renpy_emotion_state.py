"""Branch-aware tracking of visible Ren'Py character emotions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class _BranchEmotionState:
    indent: int
    baseline: dict[str, str]
    changed: set[str] = field(default_factory=set)


@dataclass
class BranchEmotionTracker:
    visible_emotions: dict[str, str] = field(default_factory=dict)
    _branch_states: list[_BranchEmotionState] = field(default_factory=list)

    def reset_for_event(self) -> None:
        self.visible_emotions.clear()
        self._branch_states.clear()

    def discard_unfinished_source_branches(self) -> None:
        if self._branch_states:
            self.visible_emotions.clear()
            self._branch_states.clear()

    def mark_changed(self, character_id: Optional[str] = None) -> None:
        for state in self._branch_states:
            if character_id is None:
                state.changed.update(state.baseline)
                state.changed.update(self.visible_emotions)
            else:
                state.changed.add(character_id)

    def close_at(
        self, indent: int, *, alternative: bool = False
    ) -> tuple[Optional[dict[str, str]], set[str]]:
        alternative_baseline = None
        alternative_changes: set[str] = set()
        while self._branch_states and indent <= self._branch_states[-1].indent:
            state = self._branch_states.pop()
            if (
                alternative
                and state.indent == indent
                and alternative_baseline is None
            ):
                alternative_baseline = state.baseline.copy()
                alternative_changes = state.changed.copy()
                self.visible_emotions = alternative_baseline.copy()
            else:
                self.visible_emotions = {
                    character_id: emotion
                    for character_id, emotion in state.baseline.items()
                    if character_id not in state.changed
                }
        return alternative_baseline, alternative_changes

    def begin_at(
        self,
        indent: int,
        baseline: Optional[dict[str, str]] = None,
        changed: Optional[set[str]] = None,
    ) -> None:
        self._branch_states.append(
            _BranchEmotionState(
                indent=indent,
                baseline=(
                    self.visible_emotions if baseline is None else baseline
                ).copy(),
                changed=set() if changed is None else changed.copy(),
            )
        )
