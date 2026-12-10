"""Standalone offline model/lineage and aggregate-operator report."""
from __future__ import annotations

from importlib.resources import files
import json
import os
from pathlib import Path
import tempfile


_MODES = ("default", "likes", "downloads")
_MODEL_FIELDS = (
    "model_id", "primary_scene", "likes", "downloads", "observed_at",
    "default_rank", "architecture_family", "root_parent_ids", "variant",
)


def _report_data(payload: dict) -> dict:
    models = [{key: model.get(key) for key in _MODEL_FIELDS if key in model}
              for model in payload.get("models", [])]
    ids = [model.get("model_id") for model in models]
    if any(not isinstance(mid, str) or not mid for mid in ids) or len(ids) != len(set(ids)):
        raise ValueError("Report models require distinct nonempty model IDs")
    known = set(ids)
    rankings = payload.get("rankings") or {}
    for mode in _MODES:
        order = rankings.get(mode)
        if not isinstance(order, list) or len(order) != len(ids) or set(order) != known:
            raise ValueError(f"Report ranking must contain the exact model roster: {mode}")
    scenes = payload.get("scenes") or list(dict.fromkeys(model.get("primary_scene") for model in models))
    if not isinstance(scenes, list) or any(not isinstance(scene, str) for scene in scenes):
        raise ValueError("Report scenes must be a list of labels")
    if len(scenes) != len(set(scenes)) or any(model.get("primary_scene") not in scenes for model in models):
        raise ValueError("Report scenes must cover every model scene exactly once")
    top10 = payload.get("scene_top10") or {}
    by_id = {model["model_id"]: model for model in models}
    for mode in _MODES:
        if not isinstance(top10.get(mode), dict):
            raise ValueError(f"Report scene Top10 is missing: {mode}")
        for scene in scenes:
            chosen = top10[mode].get(scene)
            if (not isinstance(chosen, list) or len(chosen) > 10 or len(chosen) != len(set(chosen))
                    or any(mid not in known or by_id[mid].get("primary_scene") != scene for mid in chosen)):
                raise ValueError(f"Report scene Top10 contains invalid model IDs: {mode}/{scene}")
    edge_fields = ("parent_id", "child_id", "relation", "confidence", "source", "evidence_url")
    edges = []
    for edge in payload.get("lineage_edges") or []:
        if (edge.get("confidence") in {"high", "medium"} and not edge.get("cycle") and not edge.get("conflict")
                and edge.get("relation") not in {"candidate", "component"}
                and isinstance(edge.get("parent_id"), str) and isinstance(edge.get("child_id"), str)
                and edge.get("child_id") in known):
            edges.append({key: edge.get(key) for key in edge_fields if key in edge})
    operators = [{key: row.get(key) for key in ("operator", "model_frequency_pct", "confirmed_source_occurrences")}
                 for row in payload.get("operators") or []]
    return {"title": str(payload.get("title") or "模型清单与热点算子"),
            "generated_at": payload.get("generated_at"), "models": models, "scenes": scenes,
            "rankings": {mode: rankings[mode] for mode in _MODES},
            "scene_top10": {mode: {scene: top10[mode][scene] for scene in scenes} for mode in _MODES},
            "lineage_edges": edges, "operators": operators}


def write_report(output: Path, payload: dict) -> str:
    """Atomically write a self-contained report, without any network access."""
    output = Path(output).resolve()
    path = output if output.suffix.lower() == ".html" else output / "report.html"
    data = json.dumps(_report_data(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = (data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    template = files("model_analysis").joinpath("templates").joinpath("report.html").read_text(encoding="utf-8")
    document = template.replace("__DATA__", data)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".report-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(document)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(path)
