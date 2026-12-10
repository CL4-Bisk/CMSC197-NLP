import math
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, computed_field, model_validator

from src.converter.models import DEFAULT_DIALOGUE_BOX_LIMIT, TimeOfDay


class SourceType(str, Enum):
    WEB_NOVEL = "web_novel"
    VISUAL_NOVEL = "visual_novel"


class PipelineType(str, Enum):
    PIPELINE_1 = "converter"
    PIPELINE_2 = "extractor"


class LineType(str, Enum):
    NARRATION = "narration"
    DIALOGUE = "dialogue"
    MONOLOGUE = "monologue"


class ScriptMeta(BaseModel):
    title: str
    source_type: SourceType
    pipeline: PipelineType
    schema_version: str = "1.0.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    models: dict[str, str] = Field(
        default_factory=dict, description="Model/prompt used per stage for reproducibility"
    )


class CharacterEntry(BaseModel):
    id: str = Field(..., examples=["char_001"])
    name: str = Field(..., description="Canonical character name.")
    aliases: list[str] = Field(default_factory=list)
    renpy_var: str | None = Field(
        default=None, description="Pipeline 2: Ren'Py variable, e.g. 'e'."
    )
    image_tag: str | None = Field(
        default=None, description="Pipeline 2: sprite tag, e.g. 'eileen'."
    )


class EmotionTrigger(BaseModel):
    text: str
    start: int = Field(..., ge=0, description="Char offset within line text.")
    end: int = Field(..., ge=0)


class EmotionTag(BaseModel):
    label: str = Field(..., description="Emotion label from configs/emotions.yaml.")
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    trigger: EmotionTrigger | None = Field(
        default=None, description="Optional word-level span. Leave None for line-level only."
    )


class SourceRef(BaseModel):
    chapter: int | None = None
    paragraph: int | None = None
    file: str | None = Field(default=None, description="Pipeline 2: .rpy file name.")
    line: int | None = Field(default=None, description="Pipeline 2: line number in .rpy file.")
    char_start: int | None = None
    char_end: int | None = None


class ScriptLine(BaseModel):
    id: str = Field(..., examples=["ln_000123"])
    text: str
    type: LineType
    speaker: str | None = Field(default=None, description="Character id, or None for narration.")
    emotions: list[EmotionTag] = Field(default_factory=list)
    source_ref: SourceRef | None = None

    @model_validator(mode="after")
    def check_narration_speaker(self) -> "ScriptLine":
        if self.type == LineType.NARRATION and self.speaker is not None:
            raise ValueError("Narration lines must have speaker=None.")
        return self

    @computed_field
    @property
    def dialogue_box_count(self) -> int:
        """Number of dialogue boxes this line would occupy."""
        if not self.text:
            return 0
        return max(1, math.ceil(len(self.text) / DEFAULT_DIALOGUE_BOX_LIMIT))

    @computed_field
    @property
    def exceeds_dialogue_box(self) -> bool:
        """True if line exceeds single box limit."""
        return len(self.text) > DEFAULT_DIALOGUE_BOX_LIMIT


class Scenario(BaseModel):
    id: str = Field(..., examples=["scn_001"])
    name: str = Field(..., description="Setting name, e.g. 'old classroom'.")
    time: TimeOfDay | None = Field(default=None, description="Time of day or lighting state.")
    background: str | None = Field(default=None, description="Asset name or 'black'/'placeholder'.")
    lines: list[ScriptLine] = Field(default_factory=list)


class PlotEvent(BaseModel):
    id: str = Field(..., examples=["evt_001"])
    chapter: int | None = None
    summary: str | None = None
    label: str | None = Field(
        default=None, description="Pipeline 2: Ren'Py label where event started."
    )
    characters: list[str] = Field(
        default_factory=list, description="Character ids present in this event."
    )
    scenarios: list[Scenario] = Field(default_factory=list)


class ScriptStats(BaseModel):
    total_characters: int
    total_scenarios: int
    total_events: int
    total_lines: int


class VNScript(BaseModel):
    meta: ScriptMeta
    characters: list[CharacterEntry] = Field(default_factory=list)
    events: list[PlotEvent] = Field(default_factory=list)

    @computed_field
    @property
    def stats(self) -> ScriptStats:
        scenarios = [scn for evt in self.events for scn in evt.scenarios]
        lines = [ln for scn in scenarios for ln in scn.lines]
        return ScriptStats(
            total_characters=len(self.characters),
            total_scenarios=len(scenarios),
            total_events=len(self.events),
            total_lines=len(lines),
        )
