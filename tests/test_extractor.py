import json
from pathlib import Path

import pytest

import main as cli
from main import write_vnscript
from src.extractor.renpy_parser import (
    RenPySyntaxWarning,
    extract_vnscript,
    parse_renpy_text,
)
from src.schema import (
    LineType,
    PipelineType,
    PlotEvent,
    Scenario,
    ScriptLine,
    ScriptMeta,
    SourceType,
    VNScript,
)


def test_extracts_labels_scenes_lines_speakers_and_sprite_emotion():
    source = '''define e = Character("Eileen", image="eileen")
define narrator = Character(None)

label start:
    scene bg classroom
    show eileen happy at left
    e "It's ready."
    "The room fell quiet."
    narrator "A new day began."

label ending:
    scene bg station
    e "Goodbye."
'''

    script = parse_renpy_text(source, title="Example", source_name="story.rpy")

    assert script.meta.source_type == SourceType.VISUAL_NOVEL
    assert script.meta.pipeline == PipelineType.PIPELINE_2
    assert [event.label for event in script.events] == ["start", "ending"]
    assert script.events[0].scenarios[0].background == "bg classroom"
    assert script.events[0].scenarios[0].name == "bg classroom"
    assert [line.type for line in script.events[0].scenarios[0].lines] == [
        LineType.DIALOGUE,
        LineType.NARRATION,
        LineType.NARRATION,
    ]

    dialogue, narration, narrator_line = script.events[0].scenarios[0].lines
    eileen = script.characters[0]
    assert dialogue.speaker == eileen.id
    assert dialogue.emotions[0].label == "joy"
    assert dialogue.source_ref.file == "story.rpy"
    assert dialogue.source_ref.line == 7
    assert narration.speaker is None
    assert narrator_line.speaker is None
    assert script.events[1].scenarios[0].background == "bg station"
    assert script.events[1].scenarios[0].lines[0].text == "Goodbye."


def test_scene_change_starts_scenario_and_tracks_character_presence():
    source = '''define e = Character("Eileen", image="eileen")
label start:
    show eileen sad
    e "I am worried."
    scene bg garden
    e "It is quiet here."
'''

    script = parse_renpy_text(source)
    event = script.events[0]

    assert len(event.scenarios) == 2
    assert event.scenarios[0].background is None
    assert event.scenarios[0].lines[0].emotions[0].label == "sadness"
    assert event.scenarios[1].background == "bg garden"
    assert event.scenarios[1].lines[0].emotions == []
    assert event.characters == [script.characters[0].id]


def test_unknown_show_tags_do_not_create_characters():
    source = '''define n = Character("Natsuki")
label start:
    show natsuki idle
    show natsukipissed idle
    show natsukim idle
    n "Are you alright?"
'''

    script = parse_renpy_text(source)
    event = script.events[0]

    assert [character.name for character in script.characters] == ["Natsuki"]
    assert event.characters == [script.characters[0].id]


def test_say_attributes_map_to_emotions():
    source = '''define lord = Character("Lord", image="lord")
label start:
    lord @ sigh "Indeed."
    lord neutral "This mansion has been waiting for someone like you."
    lord happy "And now it is yours."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [line.emotions[0].label for line in lines] == [
        "sadness",
        "neutral",
        "joy",
    ]


def test_audio_commands_are_not_extracted_as_story_text():
    source = '''define e = Character("Eileen")
label start:
    play music "theme.ogg"
    queue sound "footsteps.ogg"
    voice "narrator.ogg"
    e "Hello."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [line.text for line in lines] == ["Hello."]
    assert [line.type for line in lines] == [LineType.DIALOGUE]


def test_extend_continues_the_previous_say_line():
    source = '''
        define e = Character("Eileen")
        label start:
            e "Wait."
            extend " Keep listening."
            '''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert len(lines) == 1
    assert lines[0].text == "Wait. Keep listening."
    assert lines[0].speaker == script.characters[0].id
    assert lines[0].source_ref.line == 4


def test_extend_preserves_the_original_text_boundary_spacing():
    source = '''define e = Character("Eileen")
label start:
    e "Hello"
    extend ", Barney."
    e "Hello "
    extend "again."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [line.text for line in lines] == ["Hello, Barney.", "Hello again."]


def test_quoted_character_name_say_statement_resolves_known_speaker():
    source = '''define e = Character("Eileen")
label start:
    "The room was quiet." with vpunch
    "Eileen" "We should go."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [line.type for line in lines] == [
        LineType.NARRATION,
        LineType.DIALOGUE,
    ]
    assert lines[0].text == "The room was quiet."
    assert lines[1].text == "We should go."
    assert lines[1].speaker == script.characters[0].id


def test_quoted_unknown_speaker_is_dialogue_with_warning():
    source = '''label start:
    "Barney" "I am here."
'''

    with pytest.warns(
        RenPySyntaxWarning, match="speaker name 'Barney'.*parsed sources"
    ):
        script = parse_renpy_text(source)

    line = script.events[0].scenarios[0].lines[0]
    assert line.type == LineType.DIALOGUE
    assert line.speaker is None


def test_extend_without_a_previous_say_line_warns_and_is_skipped():
    source = '''
        label start:
            extend "This has no preceding line."
        '''

    with pytest.warns(RenPySyntaxWarning, match="extend has no preceding"):
        script = parse_renpy_text(source)

    assert script.events[0].scenarios == []


def test_say_attributes_allow_renpy_pause_tags_in_text():
    source = '''define lord = Character("Lord", image="lord")
label start:
    lord happy "And now...{w=1} it’s yours to claim."
'''

    script = parse_renpy_text(source)
    line = script.events[0].scenarios[0].lines[0]

    assert line.text == "And now... it’s yours to claim."
    assert line.speaker == script.characters[0].id
    assert [emotion.label for emotion in line.emotions] == ["joy"]


def test_character_definitions_with_display_interpolation_and_narrator_say():
    source = r'''define marion = Character("Marion [marion_surname]", what_prefix="\"", what_suffix="\"", who_alt="Marion says, ")
define narrator = Character(None)
label start:
    marion "We should go."
    narrator "The room fell silent."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert len(script.characters) == 1
    assert script.characters[0].name == "Marion [marion_surname]"
    assert lines[0].text == "We should go."
    assert lines[0].speaker == script.characters[0].id
    assert lines[1].text == "The room fell silent."
    assert lines[1].type == LineType.NARRATION
    assert lines[1].speaker is None


def test_translated_character_name_is_resolved_without_evaluating_renpy_code():
    source = '''
        define e = Character(_("Eileen"))
        label start:
            e "Hello."
        '''

    script = parse_renpy_text(source)
    line = script.events[0].scenarios[0].lines[0]

    assert [character.name for character in script.characters] == ["Eileen"]
    assert line.type == LineType.DIALOGUE
    assert line.speaker == script.characters[0].id


def test_multiline_character_definition_is_parsed_and_skipped_as_source():
    source = '''
        define e = Character(
                _("Eileen"),
                image="eileen",
                color="#ffffff"
            )
        label start:
            e "Hello."
    '''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [character.name for character in script.characters] == ["Eileen"]
    assert script.characters[0].image_tag == "eileen"
    assert [line.text for line in lines] == ["Hello."]
    assert lines[0].type == LineType.DIALOGUE


def test_dynamic_character_name_is_not_treated_as_narrator():
    source = '''define e = Character(character_name)
label start:
    e "Hello."
'''

    with pytest.warns(RenPySyntaxWarning, match="could not resolve character name"):
        script = parse_renpy_text(source)

    line = script.events[0].scenarios[0].lines[0]
    assert [character.name for character in script.characters] == ["e"]
    assert line.type == LineType.DIALOGUE
    assert line.speaker == script.characters[0].id


def test_character_variants_with_same_name_share_person_id():
    source = '''define barney = Character("Barney")
define barney_d = Character("Barney", color="#999999")
define barney_angry = Character("Barney", image="barney_angry")
label start:
    barney "I said that aloud."
    barney_d "I thought that."
    barney_angry "I am angry."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert len(script.characters) == 1
    character = script.characters[0]
    assert character.name == "Barney"
    assert character.renpy_var == "barney"
    assert {"barney", "barney_d", "barney_angry"} <= set(character.aliases)
    assert all(line.speaker == character.id for line in lines)
    assert script.events[0].characters == [character.id]


def test_different_resolved_names_remain_separate_characters():
    source = '''define first = Character("Alex")
define second = Character("Another Alex")
label start:
    first "First."
    second "Second."
'''

    script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [character.name for character in script.characters] == [
        "Alex",
        "Another Alex",
    ]
    assert lines[0].speaker != lines[1].speaker


def test_multiline_say_strings_do_not_create_undeclared_characters():
    source = '''define e = Character("Eileen")
label start:
    """
    It isn't finished yet. Marion's notes aren't here.
    """
    e """The doctor's office wasn't open.
    Eileen's appointment had been moved."""
    e "We should go."
    He "This speaker was never defined."
'''

    with pytest.warns(
        RenPySyntaxWarning, match="speaker variable 'He'.*parsed sources"
    ):
        script = parse_renpy_text(source)
    lines = script.events[0].scenarios[0].lines

    assert [character.name for character in script.characters] == ["Eileen"]
    assert [line.type for line in lines] == [
        LineType.NARRATION,
        LineType.DIALOGUE,
        LineType.DIALOGUE,
        LineType.DIALOGUE,
    ]
    assert "Marion's notes" in lines[0].text
    assert "Eileen's appointment" in lines[1].text
    assert lines[1].speaker == script.characters[0].id
    assert lines[3].speaker is None


def test_multiline_say_text_normalizes_whitespace():
    source = '''label start:
    """First sentence.

        Second sentence."""
'''

    script = parse_renpy_text(source)

    assert script.events[0].scenarios[0].lines[0].text == "First sentence. Second sentence."


def test_say_text_removes_renpy_and_html_markup():
    source = '''label start:
    "We have {noalt}Antimemetics{/noalt}{alt}anti-memetics{/alt}, {i}hello{/i}. <b>HTML</b> &amp; text."
'''

    script = parse_renpy_text(source)

    assert script.events[0].scenarios[0].lines[0].text == (
        "We have Antimemetics, hello. HTML & text."
    )


def test_pipeline2_json_omits_empty_null_and_dialogue_box_estimate_fields(
    tmp_path: Path,
):
    source = '''define e = Character("Eileen")
label start:
    "The room was quiet."
    e "We should go."
'''
    script = parse_renpy_text(source)
    output_path = tmp_path / "script.json"

    write_vnscript(script, str(output_path))

    output = json.loads(output_path.read_text(encoding="utf-8"))
    narration, dialogue = output["events"][0]["scenarios"][0]["lines"]
    assert "image_tag" not in output["characters"][0]
    assert "speaker" not in narration
    assert "emotions" not in narration
    assert "chapter" not in narration["source_ref"]
    assert "paragraph" not in narration["source_ref"]
    assert "char_start" not in narration["source_ref"]
    assert "char_end" not in narration["source_ref"]
    assert "emotions" not in dialogue
    assert dialogue["speaker"] == script.characters[0].id
    for line in (narration, dialogue):
        assert "dialogue_box_count" not in line
        assert "exceeds_dialogue_box" not in line


def test_pipeline1_json_keeps_dialogue_box_estimates(tmp_path: Path):
    line = ScriptLine(
        id="ln_000001",
        text="A line of dialogue.",
        type=LineType.DIALOGUE,
    )
    script = VNScript(
        meta=ScriptMeta(
            title="Novel",
            source_type=SourceType.WEB_NOVEL,
            pipeline=PipelineType.PIPELINE_1,
        ),
        events=[
            PlotEvent(
                id="evt_001",
                chapter=1,
                scenarios=[
                    Scenario(id="scn_001", name="Scene", lines=[line])
                ],
            )
        ],
    )
    output_path = tmp_path / "pipeline1.json"

    write_vnscript(script, str(output_path))

    line_data = json.loads(output_path.read_text(encoding="utf-8"))[
        "events"
    ][0]["scenarios"][0]["lines"][0]
    assert line_data["dialogue_box_count"] == 1
    assert line_data["exceeds_dialogue_box"] is False


def test_menu_choices_are_not_dialogue_and_warn_that_branches_are_flattened():
    source = '''define e = Character("Eileen")
label start:
    menu:
        "Go left":
            e "The left path."
        "Go right":
            e "The right path."
    e "We continue."
'''

    with pytest.warns(RenPySyntaxWarning, match="menu branches"):
        script = parse_renpy_text(source)

    lines = script.events[0].scenarios[0].lines
    assert [line.text for line in lines] == [
        "The left path.",
        "The right path.",
        "We continue.",
    ]


def test_if_else_branches_do_not_share_sprite_emotion_state():
    source = '''
        define e = Character("Eileen", image="e")
        label start:
            show e neutral
            if route:
                show e happy
                e "Conditional route."
            else:
                e "Alternative route."
            e "After the branch."
    '''

    with pytest.warns(RenPySyntaxWarning, match="control flow"):
        script = parse_renpy_text(source)

    lines = script.events[0].scenarios[0].lines
    assert [line.text for line in lines] == [
        "Conditional route.",
        "Alternative route.",
        "After the branch.",
    ]
    assert [[emotion.label for emotion in line.emotions] for line in lines] == [
        ["joy"],
        ["neutral"],
        [],
    ]


def test_one_sided_if_does_not_leak_emotion_after_branch():
    source = '''define e = Character("Eileen", image="e")
label start:
    if route:
        show e sad
        e "Inside the conditional."
    e "After the conditional."
'''

    with pytest.warns(RenPySyntaxWarning, match="control flow"):
        script = parse_renpy_text(source)

    lines = script.events[0].scenarios[0].lines
    assert [[emotion.label for emotion in line.emotions] for line in lines] == [
        ["sadness"],
        [],
    ]


def test_nested_if_does_not_leak_emotion_past_inner_or_outer_branch():
    source = '''define e = Character("Eileen", image="e")
label start:
    show e neutral
    if outer_route:
        if inner_route:
            show e happy
        e "After the inner conditional."
    e "After the outer conditional."
'''

    with pytest.warns(RenPySyntaxWarning, match="control flow"):
        script = parse_renpy_text(source)

    lines = script.events[0].scenarios[0].lines
    assert [[emotion.label for emotion in line.emotions] for line in lines] == [
        [],
        [],
    ]


def test_menu_choices_do_not_share_sprite_emotion_state():
    source = '''define e = Character("Eileen", image="e")
label start:
    show e neutral
    menu:
        "Left":
            show e happy
            e "Left choice."
        "Right":
            e "Right choice."
    e "After the menu."
'''

    with pytest.warns(RenPySyntaxWarning, match="menu branches"):
        script = parse_renpy_text(source)

    lines = script.events[0].scenarios[0].lines
    assert [line.text for line in lines] == [
        "Left choice.",
        "Right choice.",
        "After the menu.",
    ]
    assert [[emotion.label for emotion in line.emotions] for line in lines] == [
        ["joy"],
        ["neutral"],
        [],
    ]


def test_folder_input_is_naturally_sorted_and_source_paths_are_relative(tmp_path: Path):
    (tmp_path / "chapter_10.rpy").write_text(
        'label ten:\n    "Ten."\n', encoding="utf-8"
    )
    (tmp_path / "chapter_2.rpy").write_text(
        'label two:\n    "Two."\n', encoding="utf-8"
    )

    script = extract_vnscript(tmp_path)

    assert [event.label for event in script.events] == ["two", "ten"]
    assert script.events[0].scenarios[0].lines[0].source_ref.file == "chapter_2.rpy"


def test_pipeline2_cli_writes_one_json_per_rpy_with_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source_dir = tmp_path / "source"
    first_source = source_dir / "chapter_1" / "script.rpy"
    second_source = source_dir / "chapter_2" / "script.rpy"
    first_source.parent.mkdir(parents=True)
    second_source.parent.mkdir(parents=True)
    first_source.write_text('label first:\n    "First."\n', encoding="utf-8")
    second_source.write_text('label second:\n    "Second."\n', encoding="utf-8")
    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--pipeline", "2", str(source_dir), "-o", str(output_dir)],
    )

    cli.main()

    first_output = output_dir / "chapter_1" / "script.json"
    second_output = output_dir / "chapter_2" / "script.json"
    first_data = json.loads(first_output.read_text(encoding="utf-8"))
    second_data = json.loads(second_output.read_text(encoding="utf-8"))
    first_label = first_data["events"][0]["label"]
    second_label = second_data["events"][0]["label"]
    assert first_label == "first"
    assert second_label == "second"


def test_pipeline2_cli_folder_defaults_to_run_script_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    project_dir = tmp_path / "project"
    source_dir = tmp_path / "MyStory"
    source_dir.mkdir()
    (source_dir / "opening.rpy").write_text(
        'label start:\n    "Hello."\n', encoding="utf-8"
    )
    monkeypatch.setattr(cli, "__file__", str(project_dir / "main.py"))
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--pipeline", "2", str(source_dir)],
    )

    cli.main()

    output_path = (
        project_dir
        / "data"
        / "output"
        / "pipeline2_vn"
        / "MyStory"
        / "opening.json"
    )
    output_data = json.loads(output_path.read_text(encoding="utf-8"))
    event_label = output_data["events"][0]["label"]
    assert event_label == "start"


def test_rejects_non_rpy_file(tmp_path: Path):
    source = tmp_path / "script.txt"
    source.write_text('label start:\n    "Text."\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a .rpy file"):
        extract_vnscript(source)
