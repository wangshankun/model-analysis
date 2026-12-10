import json
from pathlib import Path
import re

import pytest

from model_analysis.report import write_report


def _payload():
    model_id = "org/model"
    modes = ("default", "likes", "downloads")
    return {
        "models": [{"model_id": model_id, "primary_scene": "视觉感知",
                    "architecture_family": "</script><report-test-marker>"}],
        "scenes": ["视觉感知"],
        "rankings": {mode: [model_id] for mode in modes},
        "scene_top10": {mode: {"视觉感知": [model_id]} for mode in modes},
        "lineage_edges": [
            {"parent_id": "org/parent", "child_id": model_id, "relation": "finetune",
             "confidence": "high", "evidence_url": "https://example.test/evidence", "excerpt": "raw excerpt"},
            {"parent_id": "org/candidate", "child_id": model_id, "relation": "candidate", "confidence": "high"},
        ],
        "operators": [{"operator": "Conv2D", "model_frequency_pct": 100.0,
                       "confirmed_source_occurrences": 7, "model_count": 10}],
        "summary": {"models_with_counts": 1, "models_without_counts": 1},
    }


def test_report_embeds_one_roster_and_only_operator_aggregates(tmp_path):
    path = Path(write_report(tmp_path, _payload()))
    assert path == tmp_path / "report.html"
    html = path.read_text(encoding="utf-8")
    assert "<report-test-marker>" not in html
    assert "模型与谱系" in html and "热点算子" in html
    data = json.loads(re.search(r'<script id="report-data"[^>]*>(.*?)</script>', html, re.S).group(1))
    assert data["models"][0]["architecture_family"] == "</script><report-test-marker>"
    assert data["operators"] == [
        {"operator": "Conv2D", "model_frequency_pct": 100.0, "confirmed_source_occurrences": 7},
    ]
    assert "summary" not in data
    assert len(data["lineage_edges"]) == 1
    assert "excerpt" not in data["lineage_edges"][0]
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_new_ranking_preserves_published_report(tmp_path):
    path = Path(write_report(tmp_path, _payload()))
    existing = path.read_bytes()
    invalid = _payload()
    invalid["rankings"]["likes"] = ["org/not-in-snapshot"]
    with pytest.raises(ValueError, match="exact model roster"):
        write_report(tmp_path, invalid)
    assert path.read_bytes() == existing
