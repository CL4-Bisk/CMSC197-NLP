"""Final Pipeline 1/Pipeline 2 JSONs share one contract, then content is scored."""

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def output(pipeline, *, text="Hello world", character="Eileen", identifier="c1", line_type="dialogue"):
    return {
        "meta": {"title": "Fixture", "pipeline": pipeline,
                 "source_type": "web_novel" if pipeline == "converter" else "visual_novel",
                 "schema_version": "1.0.0"},
        "characters": [{"id": identifier, "name": character}],
        "events": [{"id": "e1", "characters": [identifier], "scenarios": [
            {"id": "s1", "name": "room", "lines": [{"id": "l1", "text": text,
                "type": line_type, "speaker": identifier if line_type != "narration" else None}]}]}],
    }


def compare(first=None, second=None, **kwargs):
    from src.eval.paired import compare_pipeline_outputs
    return compare_pipeline_outputs(output("converter") if first is None else first,
                                    output("extractor") if second is None else second, **kwargs)


def test_final_outputs_share_contract_and_identical_content_has_full_agreement():
    report = compare()
    assert report["schema"]["same_format"] is True
    assert report["schema"]["joint_conformance_score"] == 1
    assert report["scores"]["overall"] == pytest.approx(1)
    assert report["scores"]["percent"] == 100
    assert report["scores"]["interpretation"] == "agreement"
    assert "aggregate" not in report["content"]


def test_equal_format_does_not_mean_accurate_content():
    report = compare(output("converter", text="Purple elephants dance outside"))
    assert report["schema"]["joint_conformance_score"] == 1
    assert report["scores"]["components"]["coverage"] == 0
    assert report["scores"]["overall"] < 1


def test_character_ids_can_differ_while_identities_and_content_agree():
    report = compare(output("converter", identifier="pred"), output("extractor", identifier="truth"))
    assert report["scores"]["overall"] == pytest.approx(1)
    assert report["content"]["characters"]["mapping"] == {"pred": "truth"}


def test_wrong_speaker_reduces_weighted_score_with_visible_weights():
    first = output("converter")
    first["characters"].append({"id": "other", "name": "Juan"})
    first["events"][0]["scenarios"][0]["lines"][0]["speaker"] = "other"
    report = compare(first, weights={"coverage": .5, "speakers": .5})
    assert report["scores"]["effective_weights"] == {"coverage": .5, "speakers": .5}
    assert report["scores"]["overall"] == .5
    assert report["scores"]["percent"] == 50


@pytest.mark.parametrize("mutation", ["unknown_field", "missing_events", "bad_type", "stage6", "version", "roles"])
def test_invalid_shared_outputs_get_diagnostics_and_no_content_score(mutation):
    first = output("converter")
    if mutation == "unknown_field": first["unexpected"] = 1
    elif mutation == "missing_events": first.pop("events")
    elif mutation == "bad_type": first["events"][0]["scenarios"][0]["lines"][0]["text"] = 123
    elif mutation == "stage6": first = {"stage": 6, "chapters": [], "lines": []}
    elif mutation == "version": first["meta"]["schema_version"] = "99"
    elif mutation == "roles": first = output("extractor")
    report = compare(first)
    assert report["schema"]["joint_conformance_score"] == 0
    assert report["schema"]["pipeline1"]["issues"]
    assert report["scores"]["overall"] is None
    assert report["content"] is None


def test_nested_missing_collections_and_unknown_fields_are_not_hidden_by_defaults():
    first = output("converter")
    first["events"][0]["scenarios"][0].pop("lines")
    assert compare(first)["scores"]["overall"] is None
    first = output("converter")
    first["characters"][0]["typo"] = "wrong field"
    assert compare(first)["schema"]["pipeline1"]["schema_valid"] is False


def test_computed_serializer_fields_are_accepted_and_checked():
    from src.schema import VNScript
    first = VNScript.model_validate(output("converter")).model_dump(mode="json")
    assert compare(first)["schema"]["joint_conformance_score"] == 1
    first["stats"]["total_lines"] = 999
    report = compare(first)
    assert report["schema"]["pipeline1"]["integrity_valid"] is False
    assert report["scores"]["overall"] is None


def test_dangling_references_block_joint_scoring():
    first = output("converter")
    first["events"][0]["scenarios"][0]["lines"][0]["speaker"] = "missing"
    assert compare(first)["schema"]["pipeline1"]["integrity_valid"] is False


def test_empty_reference_is_not_a_perfect_accuracy_score():
    first, second = output("converter"), output("extractor")
    for document in (first, second): document["characters"], document["events"] = [], []
    report = compare(first, second)
    assert report["schema"]["joint_conformance_score"] == 1
    assert report["scores"]["overall"] is None


def test_unavailable_selected_metrics_are_distinguished_from_empty_reference():
    report = compare(weights={"events": 1})
    assert report["content"]["coverage"]["reference_tokens"] == 2
    assert report["scores"]["overall"] is None
    assert report["status"] == "unavailable_weighted_components"


def test_unknown_emotions_are_excluded_and_accuracy_requires_verified_reference():
    report = compare(reference_verified=True)
    assert report["scores"]["interpretation"] == "accuracy_against_verified_reference"
    assert "emotions" not in report["scores"]["effective_weights"]


@pytest.mark.parametrize("weights", [{"coverage": -1}, {"other": 1}, {"coverage": float("nan")}, {"coverage": 0}])
def test_invalid_pair_weights_are_rejected(weights):
    with pytest.raises(ValueError, match="weights"):
        compare(weights=weights)


def test_comparison_does_not_mutate_either_output():
    first, second = output("converter"), output("extractor")
    originals = copy.deepcopy((first, second))
    compare(first, second)
    assert (first, second) == originals


def write_pair(tmp_path):
    first, second = tmp_path / "stage8.json", tmp_path / "pipeline2.json"
    first.write_text(json.dumps(output("converter")), encoding="utf-8")
    second.write_text(json.dumps(output("extractor")), encoding="utf-8")
    return first, second


def cli(*args):
    return subprocess.run([sys.executable, "main.py", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=30)


def test_cli_compares_one_pair_and_writes_joint_report(tmp_path):
    first, second = write_pair(tmp_path)
    report_path = tmp_path / "joint.json"
    result = cli("--compare-outputs", first, second, "-o", report_path,
                 "--weights", "coverage=.5,speakers=.5", "--reference-verified")
    assert result.returncode == 0, result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["scores"]["percent"] == 100
    assert report["scores"]["interpretation"] == "accuracy_against_verified_reference"


def test_cli_invalid_contract_writes_diagnostics_and_returns_failure(tmp_path):
    first, second = write_pair(tmp_path)
    first.write_text('{"stage":6,"lines":[]}', encoding="utf-8")
    result = cli("--compare-outputs", first, second)
    assert result.returncode == 1
    assert json.loads(result.stdout)["scores"]["overall"] is None


def test_cli_will_not_overwrite_either_input(tmp_path):
    first, second = write_pair(tmp_path)
    for target in (first, second):
        before = target.read_bytes()
        result = cli("--compare-outputs", first, second, "-o", target)
        assert result.returncode == 2
        assert "overwrite" in result.stderr
        assert target.read_bytes() == before


def test_cli_requires_reference_flag_to_be_used_with_pair_mode(tmp_path):
    first, second = write_pair(tmp_path)
    result = cli("--eval", first, second, "--reference-verified")
    assert result.returncode == 2
    assert "--compare-outputs" in result.stderr
