"""Regressions for the portable entry point and publishing the report pair."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pytest
from openpyxl import Workbook, load_workbook

from model_analysis.io_utils import write_jsonl
from model_analysis.pipeline import default_output, run_pipeline


def test_default_output_rolls_into_january_and_preserves_previous_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    now = datetime(2026, 12, 31, 16, 0, tzinfo=timezone.utc)
    first = Path("results/2027-01-01")
    assert default_output(now) == first
    first.mkdir(parents=True)
    assert default_output(now) == Path("results/2027-01-01-2")


def seed_snapshot(work_dir, *, expected_count, workers, cache_dir):
    assert expected_count == 1
    model_id = "org/base"
    revision = "1" * 40
    filename = "modeling_net.py"
    source = """from torch import nn
class Vision(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 2)
    def forward(self, pixel_values):
        return self.conv(pixel_values)
"""
    write_jsonl(work_dir / "models.jsonl", [{
        "model_id": model_id,
        "primary_scene": "视觉感知",
        "hub": {"pipeline_tag": "image-classification", "library_name": "transformers",
                "siblings": [{"rfilename": filename}]},
        "catalog_selection": {"project_rank": 1},
        "snapshot_sha": revision,
        "configs": {"config.json": {"architectures": ["Vision"],
                                    "auto_map": {"AutoModel": "modeling_net.Vision"}}},
        "sources": {filename: {"sha": revision, "text": source}},
    }])
    write_jsonl(work_dir / "lineage_edges.jsonl", [])
    workbook = Workbook()
    workbook.active.append(["model_id"])
    workbook.active.append([model_id])
    workbook.save(work_dir / "model_list.xlsx")
    workbook.close()


def test_pipeline_publishes_only_workbook_and_html(tmp_path, monkeypatch):
    monkeypatch.setattr("model_analysis.model_list.build_model_list", seed_snapshot)
    output = run_pipeline(tmp_path / "output", cache_dir=tmp_path / "cache", workers=1, expected_count=1)
    assert set(path.name for path in output.iterdir()) == {"model_list.xlsx", "report.html"}
    assert not list(tmp_path.glob(".model-analysis-*"))
    workbook = load_workbook(output / "model_list.xlsx", read_only=True)
    assert list(workbook.active.values) == [("model_id",), ("org/base",)]
    workbook.close()
    html = (output / "report.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="report-data"[^>]*>(.*?)</script>', html, re.S).group(1))
    assert [model["model_id"] for model in data["models"]] == ["org/base"]
    assert data["operators"] == [{"operator": "Conv2D", "model_frequency_pct": 100.0,
                                  "confirmed_source_occurrences": 1}]


def test_failed_analysis_does_not_publish_an_unpaired_workbook(tmp_path, monkeypatch):
    monkeypatch.setattr("model_analysis.model_list.build_model_list", seed_snapshot)

    def fail(*args, **kwargs):
        raise ValueError("operator analysis failed")

    monkeypatch.setattr("model_analysis.whole_network_counts.run_whole_network_counts", fail)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="operator analysis failed"):
        run_pipeline(output, cache_dir=tmp_path / "cache", workers=1, expected_count=1)
    assert not output.exists()
    assert not list(tmp_path.glob(".model-analysis-*"))


def test_cli_does_not_overwrite_user_files(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    previous = output / "report.html"
    previous.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="输出目录已有内容"):
        run_pipeline(output, cache_dir=tmp_path / "cache", workers=1)
    assert previous.read_text(encoding="utf-8") == "previous"
