"""Hand-checked evaluation examples; no NLP models or network required."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.eval import aligner
from src.eval import metrics
from src.schema import VNScript


def make_script(texts=(), *, types=None, speakers=None, characters=(),
                emotions=None, scenes=(), events=()):
    data = {
        "meta": {"title": "Fixture", "source_type": "visual_novel", "pipeline": "extractor"},
        "characters": list(characters), "events": [],
    }
    for i, text in enumerate(texts):
        if i == 0 or i in events:
            data["events"].append({"id": f"evt_{i}", "scenarios": []})
        scenario_list = data["events"][-1]["scenarios"]
        if not scenario_list or i in scenes:
            scenario_list.append({"id": f"scn_{i}", "name": "room", "lines": []})
        scenario_list[-1]["lines"].append({
            "id": f"ln_{i}", "text": text,
            "type": types[i] if types else "narration",
            "speaker": speakers[i] if speakers else None,
            "emotions": emotions[i] if emotions else [],
            "source_ref": {"file": "fixture.rpy", "line": i + 1},
        })
    return VNScript.model_validate(data)


def pairs(result):
    return [(g.predicted, g.reference) for g in result.groups]


def test_alignment_normalizes_formatting_and_keeps_source_locations():
    pred = make_script(['{i}“HELLO,”{/i}   world!'])
    ref = make_script(["hello world"])
    result = aligner.align_scripts(pred, ref)
    assert pairs(result) == [((0,), (0,))]
    assert result.groups[0].similarity == 1.0
    assert result.predicted[0].line.source_ref.line == 1
    assert result.predicted[0].event_index == 0
    assert result.predicted[0].scenario_index == 0


def test_gaps_do_not_shift_following_matches():
    result = aligner.align_scripts(
        make_script(["The sun rose", "Welcome", "The ship sailed"]),
        make_script(["The sun rose", "An elephant trumpeted", "Welcome"]),
    )
    assert pairs(result) == [((0,), (0,)), ((), (1,)), ((1,), (2,)), ((2,), ())]


@pytest.mark.parametrize("reverse", [False, True])
def test_alignment_supports_split_lines_in_both_directions(reverse):
    a = make_script(["Please come", "back tomorrow"])
    b = make_script(["Please come back tomorrow"])
    result = aligner.align_scripts(b, a) if reverse else aligner.align_scripts(a, b)
    assert pairs(result) == ([((0,), (0, 1))] if reverse else [((0, 1), (0,))])
    assert result.groups[0].similarity == 1


def test_alignment_does_not_use_predicted_labels_or_speakers():
    a = make_script(["Hello there"], types=["dialogue"], speakers=["unknown"])
    b = make_script(["Hello there"])
    assert pairs(aligner.align_scripts(a, b)) == [((0,), (0,))]


def test_repeated_lines_are_matched_in_order_without_reuse():
    result = aligner.align_scripts(make_script(["Yes", "Yes"]), make_script(["Yes", "Yes"]))
    assert pairs(result) == [((0,), (0,)), ((1,), (1,))]


def test_group_matching_does_not_cross_scenario_boundary():
    result = aligner.align_scripts(
        make_script(["Please come", "back tomorrow"], scenes=[1]),
        make_script(["Please come back tomorrow"]),
        aligner.AlignmentConfig(min_similarity=.95),
    )
    assert all(not g.predicted or not g.reference for g in result.groups)


def test_empty_and_punctuation_only_text_are_not_perfect_matches():
    assert pairs(aligner.align_scripts(make_script(), make_script())) == []
    result = aligner.align_scripts(make_script(["..."]), make_script(["!!!"]))
    assert all(g.similarity is None for g in result.groups)


def test_alignment_rejects_excessive_problem_size_before_allocating():
    with pytest.raises(ValueError, match="cell budget"):
        aligner.align_scripts(make_script(["A"] * 5), make_script(["B"] * 5),
                              aligner.AlignmentConfig(max_cells=10))


@pytest.mark.parametrize("kwargs", [
    {"min_similarity": float("nan")}, {"min_similarity": 0},
    {"min_similarity": 1.1}, {"max_group": 0}, {"max_cells": 0},
])
def test_invalid_alignment_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        aligner.AlignmentConfig(**kwargs)


def test_metrics_count_unmatched_content_in_coverage_and_type_scores():
    report = metrics.evaluate_scripts(make_script(["red blue"]), make_script(["red blue", "green"]))
    assert report["coverage"] == {
        "matched_tokens": 2, "predicted_tokens": 2, "reference_tokens": 3,
        "precision": 1.0, "recall": 2 / 3, "f1": .8,
    }
    assert report["line_types"]["macro_f1"] == .8
    assert report["line_types"]["confusion"]["narration"]["__missing__"] == 1
    assert any(e["kind"] == "missing_content" for e in report["errors"])


def test_speaker_mapping_uses_identity_instead_of_id_and_exposes_recovery():
    pred = make_script(["Hello there"], types=["dialogue"], speakers=["p"],
                       characters=[{"id": "p", "name": "Eileen"}])
    ref = make_script(["Hello there", "Come back"], types=["dialogue"] * 2,
                      speakers=["r"] * 2, characters=[{"id": "r", "name": "Eileen"}])
    report = metrics.evaluate_scripts(pred, ref)
    assert report["characters"]["mapping"] == {"p": "r"}
    assert report["speakers"]["matched_accuracy"] == 1
    assert report["speakers"]["reference_recovery"] == .5
    assert report["speakers"]["reference_tokens"] == 4
    assert report["speakers"]["correct_tokens"] == 2


def test_equal_ids_with_different_names_do_not_produce_correct_speakers():
    pred = make_script(["Hello"], types=["dialogue"], speakers=["c"],
                       characters=[{"id": "c", "name": "Juan"}])
    ref = make_script(["Hello"], types=["dialogue"], speakers=["c"],
                      characters=[{"id": "c", "name": "Maria"}])
    assert metrics.evaluate_scripts(pred, ref)["speakers"]["matched_accuracy"] == 0


def test_ambiguous_aliases_require_an_explicit_one_to_one_mapping():
    pred = make_script(["Hello"], characters=[{"id": "p", "name": "Alex"}])
    ref = make_script(["Hello"], characters=[
        {"id": "a", "name": "Alex One", "aliases": ["Alex"]},
        {"id": "b", "name": "Alex Two", "aliases": ["Alex"]},
    ])
    assert metrics.evaluate_scripts(pred, ref)["characters"]["mapping"] == {}
    report = metrics.evaluate_scripts(pred, ref, character_map={"p": "b"})
    assert report["characters"]["mapping"] == {"p": "b"}
    with pytest.raises(ValueError, match="character"):
        metrics.evaluate_scripts(pred, ref, character_map={"p": "does-not-exist"})


def test_split_lines_with_conflicting_types_and_speakers_are_scored_per_token():
    pred = make_script(["Please come", "back tomorrow"], types=["dialogue", "narration"],
                       speakers=["p", None], characters=[{"id": "p", "name": "Eileen"}])
    ref = make_script(["Please come back tomorrow"], types=["dialogue"], speakers=["r"],
                      characters=[{"id": "r", "name": "Eileen"}])
    report = metrics.evaluate_scripts(pred, ref)
    assert report["coverage"]["f1"] == 1
    assert report["speakers"]["matched_accuracy"] == .5
    assert report["line_types"]["confusion"]["dialogue"] == {"dialogue": 2, "narration": 2}
    assert report["line_types"]["macro_f1"] == pytest.approx(1 / 3)


def test_unknown_emotions_are_excluded_and_explicit_empty_annotations_are_scored():
    joy = [{"label": "joy"}]
    pred = make_script(["Hello", "Goodbye"], emotions=[joy, joy])
    ref = make_script(["Hello", "Goodbye"], emotions=[joy, []])
    report = metrics.evaluate_scripts(pred, ref)
    assert report["emotions"]["macro_f1"] == 1
    assert report["emotions"]["evaluated_tokens"] == 1
    assert report["emotions"]["unknown_reference_lines"] == 1
    report = metrics.evaluate_scripts(pred, ref, known_empty_emotions=["ln_1"])
    assert report["emotions"]["macro_f1"] == pytest.approx(2 / 3)
    assert report["emotions"]["evaluated_tokens"] == 2
    with pytest.raises(ValueError, match="emotion"):
        metrics.evaluate_scripts(pred, ref, known_empty_emotions=["unknown"])


def test_missing_annotated_emotions_are_false_negatives():
    ref = make_script(["Hello"], emotions=[[{"label": "joy"}]])
    report = metrics.evaluate_scripts(make_script(), ref)
    assert report["emotions"]["macro_f1"] == 0
    assert report["emotions"]["per_label"]["joy"]["false_negatives"] == 1


def test_event_and_scenario_boundaries_are_scored_independently():
    pred = make_script(["One", "Two", "Three"], events=[2])
    ref = make_script(["One", "Two", "Three"], events=[1], scenes=[2])
    report = metrics.evaluate_scripts(pred, ref)
    assert report["boundaries"]["events"]["f1"] == 0
    assert report["boundaries"]["scenarios"]["precision"] == 1
    assert report["boundaries"]["scenarios"]["recall"] == .5


def test_missing_word_next_to_boundary_prevents_false_exact_boundary_match():
    pred = make_script(["One", "Three"], scenes=[1])
    ref = make_script(["One Two", "Three"], scenes=[1])
    assert metrics.evaluate_scripts(pred, ref)["boundaries"]["scenarios"]["f1"] == 0


def test_integrity_reports_duplicates_references_and_invalid_trigger_spans():
    pred = make_script(["Hello", "Goodbye"], types=["dialogue"] * 2,
                       speakers=["unknown"] * 2)
    lines = pred.events[0].scenarios[0].lines
    lines[1].id = lines[0].id
    # Source end offset preceding start is accepted by the shared schema.
    lines[0].source_ref.char_start, lines[0].source_ref.char_end = 5, 2
    from src.schema import EmotionTag, EmotionTrigger
    lines[0].emotions = [EmotionTag(label="joy", trigger=EmotionTrigger(text="no", start=0, end=2))]
    report = metrics.evaluate_scripts(pred, make_script(["Hello", "Goodbye"]))
    kinds = {issue["kind"] for issue in report["integrity"]["predicted"]}
    assert {"duplicate_id", "unknown_speaker", "invalid_source_offsets", "invalid_trigger"} <= kinds


def test_empty_reports_have_null_scores_and_finite_json():
    report = metrics.evaluate_scripts(make_script(), make_script())
    assert report["coverage"]["f1"] is None
    assert report["line_types"]["macro_f1"] is None
    assert report["speakers"]["matched_accuracy"] is None
    assert report["emotions"]["macro_f1"] is None
    assert report["aggregate"]["score"] is None
    json.dumps(report, allow_nan=False)


def test_weights_are_validated_and_only_defined_components_are_aggregated():
    pred = make_script(["Hello"], types=["dialogue"])
    report = metrics.evaluate_scripts(pred, make_script(["Hello"]))
    assert report["aggregate"]["effective_weights"] == {"lines": 1.0}
    assert report["aggregate"]["score"] == 0
    for weights in ({"lines": -1}, {"other": 1}, {"lines": float("nan")}, {"lines": 0}):
        with pytest.raises(ValueError, match="weights"):
            metrics.evaluate_scripts(pred, pred, weights=weights)


ROOT = Path(__file__).resolve().parents[1]


def write_fixture(path, script=None):
    path.write_text((script or make_script(["Hello world"])).model_dump_json(), encoding="utf-8")
    return path


def run_cli(*args):
    return subprocess.run([sys.executable, "main.py", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=30)


def test_cli_writes_machine_readable_stdout_and_report_file(tmp_path):
    pred = write_fixture(tmp_path / "pred.json")
    ref = write_fixture(tmp_path / "ref.json")
    result = run_cli("--eval", pred, ref)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["coverage"]["f1"] == 1
    output = tmp_path / "reports" / "report.json"
    result = run_cli("--eval", pred, ref, "-o", output, "--weights", "lines=1")
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["aggregate"]["score"] == 1
    assert result.stdout == ""


def test_cli_evaluation_does_not_import_converter_or_nlp_libraries(tmp_path):
    pred = write_fixture(tmp_path / "pred.json")
    bootstrap = '''
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("src.converter", "spacy", "torch", "transformers", "numpy")):
            raise ImportError("Evaluation imported NLP code: " + fullname)
sys.meta_path.insert(0, Block())
import main
main.main()
'''
    result = subprocess.run([sys.executable, "-c", bootstrap, "--eval", str(pred), str(pred)],
                            cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["coverage"]["f1"] == 1


@pytest.mark.parametrize("options", [
    ["--min-similarity", "nan"], ["--max-group", "0"], ["--max-cells", "1"],
    ["--weights", "lines=-1"], ["--weights", "lines=1,lines=2"],
    ["--weights", "garbage"], ["--pipeline", "2"], ["--is-text"],
])
def test_cli_invalid_options_fail_without_tracebacks(tmp_path, options):
    pred = write_fixture(tmp_path / "pred.json")
    result = run_cli("--eval", pred, pred, *options)
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr
    assert "unrecognized arguments" not in result.stderr


def test_cli_rejects_invalid_json_and_schema(tmp_path):
    pred = write_fixture(tmp_path / "pred.json")
    ref = tmp_path / "ref.json"
    for text in ("not json", "{}"):
        ref.write_text(text, encoding="utf-8")
        result = run_cli("--eval", pred, ref)
        assert result.returncode == 2
        assert "ref.json" in result.stderr
        assert "Traceback" not in result.stderr
        assert "unrecognized arguments" not in result.stderr


def test_cli_refuses_to_overwrite_either_input(tmp_path):
    pred = write_fixture(tmp_path / "pred.json")
    ref = write_fixture(tmp_path / "ref.json")
    for target in (pred, ref):
        original = target.read_bytes()
        result = run_cli("--eval", pred, ref, "-o", target)
        assert result.returncode == 2
        assert "Refusing to overwrite" in result.stderr
        assert target.read_bytes() == original


def test_cli_reads_character_map_and_known_empty_emotion_annotations(tmp_path):
    joy = [{"label": "joy"}]
    pred = write_fixture(tmp_path / "pred.json", make_script(["Hello"], types=["dialogue"],
        speakers=["p"], characters=[{"id": "p", "name": "Alias"}], emotions=[joy]))
    ref = write_fixture(tmp_path / "ref.json", make_script(["Hello"], types=["dialogue"],
        speakers=["r"], characters=[{"id": "r", "name": "Eileen"}]))
    mapping = tmp_path / "mapping.json"
    mapping.write_text('{"p":"r"}', encoding="utf-8")
    mask = tmp_path / "known-empty.json"
    mask.write_text('["ln_0"]', encoding="utf-8")
    result = run_cli("--eval", pred, ref, "--character-map", mapping,
                     "--known-empty-emotions", mask)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["speakers"]["matched_accuracy"] == 1
    assert report["emotions"]["macro_f1"] == 0


def test_fuzzy_alignment_only_counts_equal_words_as_preserved():
    report = metrics.evaluate_scripts(make_script(["The door opened slowly"]),
                                      make_script(["The door opened quietly"]))
    assert report["counts"]["matched_groups"] == 1
    assert report["coverage"]["matched_tokens"] == 3
    assert report["coverage"]["f1"] == .75


def test_converter_config_builders_remain_callable_after_lazy_imports():
    import main
    assert main.build_emotion_config({"emotions": {"min_words_for_emotion": 4}}).min_words_for_emotion == 4
    assert main.build_segmenter_config({"segmenter": {"window_size": 7}}).window_size == 7


def test_stdout_json_supports_unicode_with_a_legacy_console_encoding(tmp_path):
    pred = write_fixture(tmp_path / "pred.json", make_script(["こんにちは世界"]))
    result = subprocess.run([sys.executable, "main.py", "--eval", str(pred), str(pred)],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=30,
                            env={**os.environ, "PYTHONIOENCODING": "ascii"})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["alignment"][0]["predicted"][0]["text"] == "こんにちは世界"


def test_fully_missing_lines_inside_fuzzy_groups_are_counted_as_missing():
    report = metrics.evaluate_scripts(
        make_script(["This is a rather long sentence.", "Here we begin."]),
        make_script(["No", "This is a rather long sentence.", "Here we begin."]),
    )
    assert report["counts"]["missing_lines"] == 1
    assert report["coverage"]["matched_tokens"] == 9
    assert report["coverage"]["reference_tokens"] == 10


@pytest.mark.parametrize("contents", ["null", '{"p":"r1","p":"r2"}'])
def test_cli_rejects_null_or_duplicate_keys_in_character_maps(tmp_path, contents):
    pred = write_fixture(tmp_path / "pred.json", make_script(["Hello"],
                         characters=[{"id": "p", "name": "Eileen"}]))
    ref = write_fixture(tmp_path / "ref.json", make_script(["Hello"], characters=[
        {"id": "r1", "name": "Eileen"}, {"id": "r2", "name": "Bob"}]))
    mapping = tmp_path / "mapping.json"
    mapping.write_text(contents, encoding="utf-8")
    result = run_cli("--eval", pred, ref, "--character-map", mapping)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_known_empty_emotion_annotations_require_unique_ids(tmp_path):
    script = make_script(["Hello"])
    with pytest.raises(ValueError, match="unique"):
        metrics.evaluate_scripts(script, script, known_empty_emotions=["ln_0", "ln_0"])
    pred = write_fixture(tmp_path / "pred.json", script)
    mask = tmp_path / "known-empty.json"
    mask.write_text('["ln_0","ln_0"]', encoding="utf-8")
    result = run_cli("--eval", pred, pred, "--known-empty-emotions", mask)
    assert result.returncode == 2
    assert "unique" in result.stderr


def test_duplicate_character_ids_still_block_ambiguous_automatic_names():
    pred = make_script(["Hello"], types=["dialogue"], speakers=["p"],
                       characters=[{"id": "p", "name": "Sam"}])
    ref = make_script(["Hello"], types=["dialogue"], speakers=["r"], characters=[
        {"id": "r", "name": "Sam"}, {"id": "dup", "name": "Sam"},
        {"id": "dup", "name": "Jamie"},
    ])
    report = metrics.evaluate_scripts(pred, ref)
    assert report["characters"]["mapping"] == {}
    assert report["speakers"]["matched_accuracy"] == 0
    assert set(report["characters"]["ambiguous_candidates"]["p"]) == {"r", "dup"}
    reverse = metrics.evaluate_scripts(ref, pred)
    assert reverse["characters"]["mapping"] == {}


def test_duplicated_reference_speaker_ids_are_unknown_for_scoring():
    pred = make_script(["Hello"], types=["dialogue"], speakers=["p"],
                       characters=[{"id": "p", "name": "Sam"}])
    ref = make_script(["Hello"], types=["dialogue"], speakers=["dup"], characters=[
        {"id": "dup", "name": "Sam"}, {"id": "dup", "name": "Jamie"},
    ])
    report = metrics.evaluate_scripts(pred, ref)
    assert report["speakers"]["reference_tokens"] == 0
    assert report["speakers"]["matched_accuracy"] is None
