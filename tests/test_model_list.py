"""Fresh model-list builds keep only the snapshots required by the report."""
from hashlib import sha256
from importlib import resources
from pathlib import Path

from openpyxl import load_workbook
import pytest

from model_analysis.catalog import TASKS
from model_analysis.io_utils import read_jsonl
from model_analysis.model_list import (apply_current_ranks, build_model_list, choose_priorities,
                                       load_scope_reviews, write_model_workbook)
from model_analysis.lineage import build_lineage


def capture_fixture(count=10):
    return {"rows": [
        {"id": f"org/model-{i:02}", "pipeline_tag": "image-classification",
         "source_task": "image-classification", "likes": 100 - i, "downloads": 50 + i,
         "sha": "1" * 40, "observed_at": "2026-12-10T00:00:00+00:00"}
        for i in range(count)],
        "task_audit": {task: {"complete": True} for task in TASKS},
        "summary": {"complete": True}, "census_complete": True}


def mock_collection(monkeypatch, *, fixture=None, captured_paths=None, metadata_paths=None):
    def capture(client):
        assert client.offline is False
        if captured_paths is not None:
            captured_paths.append(client.cache_dir)
        return fixture if fixture is not None else capture_fixture()

    def metadata(models, client):
        if metadata_paths is not None:
            metadata_paths.append(client.cache_dir)
        for i, model in enumerate(models):
            model["hub"].update(likes=120 + i, library_name="transformers", siblings=[])
            model["metadata_status"] = "ok"
        return models

    def configs(models, client, *, readmes=True, source_limit=2):
        assert readmes is True and source_limit == 2
        for model in models:
            model["configs"]["config.json"] = {"model_type": "vit", "architectures": ["ViTModel"],
                                               "hidden_size": 8, "num_hidden_layers": 2}
        return models

    monkeypatch.setattr("model_analysis.model_list.collect_candidate_pool", capture)
    monkeypatch.setattr("model_analysis.model_list.collect_metadata", metadata)
    monkeypatch.setattr("model_analysis.model_list.collect_configs", configs)


def workbook_rows(path, sheet):
    book = load_workbook(path, read_only=False, data_only=False)
    ws = book[sheet]
    headers = [cell.value for cell in ws[1]]
    return book, [dict(zip(headers, values)) for values in ws.iter_rows(min_row=2, values_only=True)]


def seed_models():
    models = []
    for name, likes, family in [("base", 10, "TestModel"), ("tuned", 20, "TestModel"), ("image", None, "OtherModel")]:
        scene = "图像生成" if name == "image" else "多模态理解"
        models.append({"model_id": "org/" + name, "primary_scene": scene, "supported_scenes": [scene],
                       "hub": {"library_name": "transformers", "likes": likes, "downloads": 1},
                       "configs": {"config.json": {"model_type": "test", "architectures": [family],
                                                   "hidden_size": 8, "num_hidden_layers": 2}},
                       "sources": {}, "legacy": {}, "errors": [], "metadata_status": "ok"})
    apply_current_ranks(models)
    return build_lineage(models)


def test_fresh_capture_preserves_selection_and_writes_only_three_work_artifacts(tmp_path, monkeypatch):
    mock_collection(monkeypatch)
    work = tmp_path / "work"
    result = build_model_list(work, expected_count=2, workers=1, cache_dir=tmp_path / "cache")
    assert {p.name for p in work.iterdir()} == {"models.jsonl", "lineage_edges.jsonl", "model_list.xlsx"}
    rows = read_jsonl(work / "models.jsonl")
    assert [row["model_id"] for row in rows] == ["org/model-00", "org/model-01"]
    assert [row["catalog_selection"]["likes"] for row in rows] == [100, 99]
    assert [row["current_catalog_rank"] for row in rows] == [2, 1]
    assert result["model_count"] == 2
    assert result["catalog_capture"]["selection"]["strict_top20"]["count"] == 2
    assert result["models_sha256"] == sha256((work / "models.jsonl").read_bytes()).hexdigest()
    book, exported = workbook_rows(work / "model_list.xlsx", "模型清单")
    assert [row["Hub 全局名次"] for row in exported] == [1, 2]
    assert [row["入选点赞"] for row in exported] == [100, 99]
    assert [row["采集热度排名"] for row in exported] == [2, 1]
    book.close()


def test_each_invocation_captures_fresh_but_metadata_uses_explicit_shared_cache(tmp_path, monkeypatch):
    captures, metadata = [], []
    mock_collection(monkeypatch, captured_paths=captures, metadata_paths=metadata)
    cache = tmp_path / "cache"
    build_model_list(tmp_path / "first", expected_count=2, cache_dir=cache)
    build_model_list(tmp_path / "second", expected_count=2, cache_dir=cache)
    assert len(captures) == 2 and captures[0] != captures[1]
    assert all(not path.exists() for path in captures)
    assert metadata == [cache, cache]


def test_incomplete_census_fails_before_enrichment_or_snapshot_writes(tmp_path, monkeypatch):
    capture = capture_fixture()
    capture["census_complete"] = False
    mock_collection(monkeypatch, fixture=capture)
    with pytest.raises(ValueError, match="全部主任务"):
        build_model_list(tmp_path / "work", expected_count=2, cache_dir=tmp_path / "cache")
    assert not list((tmp_path / "work").iterdir())


def test_strict_top20_shortfall_does_not_silently_expand_population(tmp_path, monkeypatch):
    mock_collection(monkeypatch, fixture=capture_fixture(5))
    with pytest.raises(ValueError):
        build_model_list(tmp_path / "work", expected_count=2, cache_dir=tmp_path / "cache")
    assert not list((tmp_path / "work").iterdir())


def test_resource_reviews_match_preserved_asset_and_load_outside_checkout(tmp_path, monkeypatch):
    content = resources.files("model_analysis").joinpath("data").joinpath("scope_reviews.json").read_bytes()
    monkeypatch.chdir(tmp_path)
    reviews = load_scope_reviews()
    assert len(reviews) == 41
    assert sum(item.get("decision") == "exclude_nonvisual" for item in reviews) == 11
    assert any(item["id"] == "FlashLabs/Chroma-4B" and item["sha"] == "cf4d2f87e7b14604b4942af134e7a826e5f4fb48" for item in reviews)
    assert sha256(content).hexdigest() == "a27c979c60b7c714ae0ecae1d1bbdf20b2ba85ed465cf65baefd8509710557e2"


def test_workbook_uses_actual_priority_subset_and_treats_hub_text_as_data(tmp_path):
    lineage = seed_models()
    models, groups = lineage["models"], lineage["groups"]
    models[0]["legacy"]["Institution"] = '=HYPERLINK("https://example.invalid")'
    priorities = choose_priorities(models, groups)[:1]
    target = tmp_path / "model_list.xlsx"
    result = write_model_workbook(target, models, priorities, groups, expected_count=3)
    assert result["priority_count"] == 1
    assert {p.name for p in tmp_path.iterdir()} == {"model_list.xlsx"}
    book, rows = workbook_rows(target, "模型清单")
    assert [row["model_id"] for row in rows if row["优先代表"]] == [priorities[0]["model_id"]]
    assert rows[0]["组内代表模型"] == "org/tuned"
    assert rows[0]["组内仓库数"] == 2
    assert rows[2]["采集热度排名"] is None
    column = [cell.value for cell in book["模型清单"][1]].index("原表机构") + 1
    assert book["模型清单"].cell(2, column).data_type == "s"
    book.close()


@pytest.mark.parametrize("change", ["outside", "stale_group", "duplicate", "stale_representative"])
def test_workbook_rejects_inconsistent_priority_or_group_data(tmp_path, change):
    lineage = seed_models()
    models, groups = lineage["models"], lineage["groups"]
    priorities = choose_priorities(models, groups)
    if change == "outside": priorities[0]["model_id"] = "outside/repo"
    elif change == "stale_group": priorities[0]["analysis_group_id"] = "wrong-group"
    elif change == "duplicate": priorities.append(dict(priorities[0]))
    else: groups[0]["representative_id"] = "outside/repo"
    with pytest.raises(ValueError):
        write_model_workbook(tmp_path / "model_list.xlsx", models, priorities, groups, expected_count=3)
    assert not (tmp_path / "model_list.xlsx").exists()


@pytest.mark.parametrize("kwargs", [{"expected_count": 0}, {"expected_count": True}, {"workers": 0}, {"workers": 33}, {"workers": True}])
def test_invalid_controls_fail_before_collection(tmp_path, kwargs):
    with pytest.raises(ValueError):
        build_model_list(tmp_path / "work", **kwargs)
    assert not (tmp_path / "work").exists()


def test_existing_work_artifacts_are_not_overwritten(tmp_path):
    (tmp_path / "models.jsonl").write_text("preserve")
    with pytest.raises(ValueError, match="already contains"):
        build_model_list(tmp_path, expected_count=1)
    assert (tmp_path / "models.jsonl").read_text() == "preserve"


def test_missing_heat_is_not_zero_and_does_not_reorder_models():
    rows = [{"model_id": "org/a", "hub": {}}, {"model_id": "org/b", "hub": {"likes": 0}}]
    apply_current_ranks(rows)
    assert [row["model_id"] for row in rows] == ["org/a", "org/b"]
    assert rows[0]["current_catalog_rank"] is None and rows[1]["current_catalog_rank"] == 1
