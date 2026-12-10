"""Report views cannot alter the roster or promote unsupported family claims."""
import copy
import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from model_analysis.io_utils import write_jsonl
from model_analysis.report_catalog import build_report_catalog


def model(mid, *, scene="多模态理解", family=None, likes=0, downloads=0, project=None, current=None):
    return {"model_id": mid, "source_row": 2, "primary_scene": scene, "supported_scenes": [scene],
            "architecture_family": family, "lineage_family_id": "same-ancestor-family",
            "analysis_group_id": "group-" + mid, "parent_ids": ["external/unverified"],
            "root_parent_ids": ["external/unverified"], "variant": "base",
            "catalog_selection": {"project_rank": project}, "current_catalog_rank": current,
            "hub": {"likes": likes, "downloads": downloads}, "configs": {}, "sources": {},
            "legacy": {}, "metadata_status": "ok", "errors": []}


def edge(parent, child, relation="derived", confidence="high", **extra):
    return {"parent_id": parent, "child_id": child, "relation": relation, "confidence": confidence,
            "source": "hub.baseModels", "evidence_url": "https://huggingface.co/owner/model/blob/revision/README.md",
            "cycle": False, "conflict": False, **extra}


def build(tmp_path, models, edges=()):
    write_jsonl(tmp_path / "models.jsonl", models)
    write_jsonl(tmp_path / "lineage_edges.jsonl", edges)
    return build_report_catalog(tmp_path, expected_count=len(models))


def test_default_uses_saved_selection_before_current_heat_without_reordering_input(tmp_path):
    rows = [model("org/low", likes=1, project=1, current=99),
            model("org/high", likes=100, project=2, current=1),
            model("org/current", likes=50, current=3),
            model("org/unranked", likes=10000)]
    before = copy.deepcopy(rows)
    payload = build(tmp_path, rows)
    assert rows == before
    assert [row["model_id"] for row in payload["models"]] == [row["model_id"] for row in rows]
    assert payload["rankings"]["default"] == ["org/low", "org/high", "org/current", "org/unranked"]
    assert [row["default_rank"] for row in payload["models"]] == [1, 2, 3, 4]
    assert payload["models"][0]["default_rank_basis"] == "catalog_selection.project_rank"
    assert payload["models"][2]["default_rank_basis"] == "current_catalog_rank"
    assert payload["models"][3]["default_rank_basis"] == "likes_downloads_id_fallback"


def test_independent_numeric_sorts_use_id_ties_not_the_other_metric(tmp_path):
    rows = [model("org/z", likes=10, downloads=100), model("org/a", likes=10, downloads=1),
            model("org/b", likes=1, downloads=100), model("org/zero", likes=0, downloads=0),
            model("org/missing", likes=None, downloads=None)]
    result = build(tmp_path, rows)
    assert result["rankings"]["likes"] == ["org/a", "org/z", "org/b", "org/zero", "org/missing"]
    assert result["rankings"]["downloads"] == ["org/b", "org/z", "org/a", "org/zero", "org/missing"]
    assert result["rankings"]["default"] == ["org/z", "org/a", "org/b", "org/zero", "org/missing"]
    assert result["catalog_metadata"]["missing_likes"] == 1


def test_invalid_metric_values_are_missing_and_never_zero_imputed(tmp_path):
    rows = [model("org/zero", likes=0), model("org/string", likes="20"), model("org/bool", likes=True),
            model("org/negative", likes=-1), model("org/infinite", likes=float("inf")), model("org/nan", likes=float("nan"))]
    result = build(tmp_path, rows)
    assert result["rankings"]["likes"][0] == "org/zero"
    assert all(row["likes"] is None for row in result["models"][1:])


def test_scene_top10_changes_with_sort_and_dedups_architecture_not_ancestor(tmp_path):
    rows = [model("org/a-base", family="A", likes=100, downloads=1),
            model("org/a-tuned", family="A", likes=99, downloads=999),
            model("org/b", family="B", likes=90, downloads=2),
            model("org/unknown1", family="unknown:same", likes=80, downloads=3),
            model("org/unknown2", family="unknown:same", likes=70, downloads=4),
            model("org/unverified1", family="unverified:same", likes=60, downloads=5),
            model("org/unverified2", family="unverified:same", likes=50, downloads=6),
            model("org/image", scene="图像生成", family="A", likes=1000, downloads=1000)]
    result = build(tmp_path, rows)
    likes, downloads = result["scene_top10"]["likes"], result["scene_top10"]["downloads"]
    assert likes["多模态理解"] == ["org/a-base", "org/b", "org/unknown1", "org/unknown2", "org/unverified1", "org/unverified2"]
    assert downloads["多模态理解"][0] == "org/a-tuned"
    assert likes["图像生成"] == ["org/image"]
    assert len(result["scenes"]) == 5
    assert likes["3D生成"] == []
    assert len({row["model_id"] for row in result["models"]}) == len(rows)


def test_top10_limit_is_per_primary_scene_and_unknowns_remain_separate(tmp_path):
    rows = [model(f"org/{i:02}", family=None, likes=20-i) for i in range(12)]
    rows[0]["supported_scenes"].append("图像生成")
    result = build(tmp_path, rows)
    assert len(result["scene_top10"]["likes"]["多模态理解"]) == 10
    assert result["scene_top10"]["likes"]["图像生成"] == []


def test_only_confirmed_nonconflicting_parent_edges_reach_projection(tmp_path):
    rows = [model("org/parent", family="A"), model("org/child", family="B")]
    edges = [edge("org/parent", "org/child"), edge("external/base", "org/child", "merge", "medium"),
             edge("external/low", "org/child", confidence="low"), edge("external/component", "org/child", "component"),
             edge("external/name", "org/child", "candidate"), edge("external/cycle", "org/child", cycle=True),
             edge("external/conflict", "org/child", conflict=True), edge("external/unknown", "outside/child")]
    result = build(tmp_path, rows, edges)
    assert {(row["parent_id"], row["child_id"]) for row in result["lineage_edges"]} == {("org/parent", "org/child"), ("external/base", "org/child")}
    assert result["models"][1]["parent_ids"] == ["external/base", "org/parent"]
    assert result["models"][1]["root_parent_ids"] == ["external/base", "org/parent"]
    assert result["models"][1]["recorded_parent_ids"] == ["external/unverified"]
    assert result["models"][0]["architecture_family"] == "A"
    assert result["models"][1]["architecture_family"] == "B"
    assert result["external_nodes"] == [{"model_id": "external/base", "in_catalog": False, "node_type": "external_ancestor"}]


def test_unmarked_cycles_conflicts_and_unsafe_evidence_urls_are_defensive(tmp_path):
    rows = [model("org/a"), model("org/b"), model("org/c")]
    edges = [edge("org/a", "org/b"), edge("org/b", "org/a"),
             edge("external/conflict", "org/c", "finetune"), edge("external/conflict", "org/c", "quantized"),
             edge("external/safe", "org/c", evidence_url="javascript:alert(1)")]
    result = build(tmp_path, rows, edges)
    assert len(result["lineage_edges"]) == 1
    assert result["lineage_edges"][0]["evidence_url"] is None
    assert result["catalog_metadata"]["excluded_lineage_edges"]["detected_cycle"] == 2
    assert result["catalog_metadata"]["excluded_lineage_edges"]["detected_conflict"] == 2


def test_missing_edges_are_explicit_and_derivation_is_opt_in_read_only(tmp_path):
    rows = [model("org/child")]
    rows[0]["hub"]["cardData"] = {"base_model": "external/base"}
    write_jsonl(tmp_path / "models.jsonl", rows)
    before = hashlib.sha256((tmp_path / "models.jsonl").read_bytes()).hexdigest()
    result = build_report_catalog(tmp_path, expected_count=1)
    assert result["catalog_metadata"]["lineage_edge_source"] == "unavailable"
    assert result["lineage_edges"] == []
    assert result["models"][0]["parent_ids"] == []
    with patch("model_analysis.collector.HubClient.get", side_effect=AssertionError("network must never run")):
        derived = build_report_catalog(tmp_path, expected_count=1, derive_missing_lineage=True)
    assert derived["catalog_metadata"]["lineage_edge_source"] == "derived_in_memory_from_snapshot"
    assert derived["models"][0]["parent_ids"] == ["external/base"]
    assert not (tmp_path / "lineage_edges.jsonl").exists()
    assert before == hashlib.sha256((tmp_path / "models.jsonl").read_bytes()).hexdigest()


def test_exact_count_and_case_insensitive_unique_membership_are_enforced(tmp_path):
    write_jsonl(tmp_path / "models.jsonl", [model("org/a")])
    with pytest.raises(ValueError, match="Expected"):
        build_report_catalog(tmp_path, expected_count=4000)
    write_jsonl(tmp_path / "models.jsonl", [model("org/a"), model("ORG/A")])
    with pytest.raises(ValueError, match="duplicate"):
        build_report_catalog(tmp_path, expected_count=2)
