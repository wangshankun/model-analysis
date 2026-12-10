"""Read-only report projection of one approved model snapshot.

Ranking views never change catalog membership or the saved selection. Ancestry
uses only supported, non-conflicting parent edges; architecture is a separate
display/grouping dimension and is never inferred from a shared ancestor here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import math
from pathlib import Path
from urllib.parse import urlparse

from .catalog import SCENES
from .io_utils import read_jsonl

RANK_MODES = ("default", "likes", "downloads")
_UNKNOWN_FAMILIES = {"unknown", "unverified", "none", "null", "待核", "未知", "未确认", "未识别"}


def _metric(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _rank(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _id_key(model_id):
    return model_id.casefold(), model_id


def _url(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = urlparse(value)
        return value if parsed.scheme in {"http", "https"} and parsed.netloc and not parsed.username and not parsed.password else None
    except ValueError:
        return None


def _architecture_key(model):
    family = model.get("architecture_family")
    normalized = family.strip().casefold() if isinstance(family, str) else ""
    if (not normalized or normalized in _UNKNOWN_FAMILIES or
            normalized.startswith(("unknown:", "unverified:"))):
        return "model:" + model["model_id"], False
    # Preserve exact family identities; case-insensitive text is not sufficient
    # evidence to combine differently declared architecture names.
    return "architecture:" + family, True


def rank_model_ids(models, mode="default"):
    """Return a complete ordering, with metric ties resolved only by model ID."""
    if mode not in RANK_MODES:
        raise ValueError(f"Unknown catalog rank mode: {mode}")

    def key(row):
        identity = _id_key(row["model_id"])
        if mode != "default":
            value = _metric(row.get(mode))
            return (value is None, -(value or 0), *identity)
        selected = _rank(row.get("project_rank"))
        current = _rank(row.get("current_catalog_rank"))
        position = selected if selected is not None else current
        if position is not None:
            return (False, position, False, 0, False, 0, *identity)
        likes, downloads = _metric(row.get("likes")), _metric(row.get("downloads"))
        return (True, 0, likes is None, -(likes or 0), downloads is None, -(downloads or 0), *identity)

    return [row["model_id"] for row in sorted(models, key=key)]


def scene_representatives(models, ordered_ids, *, limit=10):
    """First model per known architecture in each primary scene and ordering."""
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Representative limit must be a positive integer")
    by_id = {row["model_id"]: row for row in models}
    seen = {scene: set() for scene in SCENES}
    result = {scene: [] for scene in SCENES}
    for mid in ordered_ids:
        row = by_id[mid]
        scene = row["primary_scene"]
        family_key = row.get("architecture_key") or _architecture_key(row)[0]
        if len(result[scene]) < limit and family_key not in seen[scene]:
            result[scene].append(mid)
            seen[scene].add(family_key)
    return result


def _confirmed_edges(raw_edges, catalog):
    """Keep documented parent direction, without promoting auxiliary links."""
    from .lineage import _mark_cycles

    ignored, pending = Counter(), []
    for original in raw_edges:
        if not isinstance(original, dict):
            ignored["invalid_edge"] += 1
            continue
        parent, child = original.get("parent_id"), original.get("child_id")
        relation = original.get("relation")
        if not isinstance(parent, str) or not parent.strip() or not isinstance(child, str) or child.casefold() not in catalog:
            ignored["invalid_or_outside_child"] += 1
            continue
        if relation in {"candidate", "component"}:
            ignored[relation] += 1
            continue
        if not isinstance(relation, str) or not relation:
            ignored["missing_relation"] += 1
            continue
        if original.get("confidence") not in {"medium", "high"}:
            ignored["low_or_unknown_confidence"] += 1
            continue
        if original.get("cycle") or original.get("conflict"):
            ignored["cycle" if original.get("cycle") else "conflict"] += 1
            continue
        edge = deepcopy(original)
        edge.update(parent_id=catalog.get(parent.casefold(), parent), child_id=catalog[child.casefold()],
                    in_catalog=parent.casefold() in catalog, cycle=False, conflict=False)
        edge["evidence_url"] = _url(edge.get("evidence_url"))
        if isinstance(edge.get("evidence"), list):
            edge["evidence"] = [{**item, "evidence_url": _url(item.get("evidence_url"))}
                                for item in edge["evidence"] if isinstance(item, dict)]
        pending.append(edge)

    # Verify saved flags defensively: an unmarked cycle or two incompatible
    # specific relations must not become a confirmed visualization edge.
    relations = defaultdict(set)
    for edge in pending:
        if edge["relation"] != "derived":
            relations[edge["parent_id"], edge["child_id"]].add(edge["relation"])
    _mark_cycles(pending)
    merged = {}
    for edge in pending:
        if edge["cycle"] or len(relations[edge["parent_id"], edge["child_id"]]) > 1:
            ignored["detected_cycle" if edge["cycle"] else "detected_conflict"] += 1
            continue
        key = edge["parent_id"], edge["child_id"], edge["relation"]
        if key in merged:
            ignored["duplicate"] += 1
            saved = merged[key]
            if edge["confidence"] == "high":
                saved["confidence"] = "high"
            for evidence in edge.get("evidence") or []:
                if evidence not in saved.setdefault("evidence", []):
                    saved["evidence"].append(evidence)
        else:
            merged[key] = edge
    return sorted(merged.values(), key=lambda item: (*_id_key(item["child_id"]), *_id_key(item["parent_id"]), item["relation"])), dict(ignored)


def build_report_catalog(snapshot_dir, *, expected_count=4000, derive_missing_lineage=False):
    """Build JSON-serializable report data without writing or fetching anything.

    Missing saved edges remain explicitly unavailable unless the caller opts in
    to rebuilding only lineage evidence from the approved local model snapshot.
    Rebuilt model/group assignments are not substituted into the report roster.
    """
    directory = Path(snapshot_dir)
    models_path, edges_path = directory / "models.jsonl", directory / "lineage_edges.jsonl"
    original_models = read_jsonl(models_path)
    if expected_count is not None and len(original_models) != expected_count:
        raise ValueError(f"Expected {expected_count} report models, found {len(original_models)}")
    catalog = {}
    for model in original_models:
        if not isinstance(model, dict):
            raise ValueError("Model snapshot must contain objects")
        mid = model.get("model_id")
        if not isinstance(mid, str) or not mid.strip() or mid.casefold() in catalog:
            raise ValueError(f"Invalid or duplicate report model ID: {mid}")
        if model.get("primary_scene") not in SCENES:
            raise ValueError(f"Invalid primary scene for report model: {mid}")
        catalog[mid.casefold()] = mid

    issues = []
    if edges_path.exists():
        raw_edges = read_jsonl(edges_path)
        edge_source = "saved_lineage_edges"
    elif derive_missing_lineage:
        from .lineage import build_lineage
        raw_edges = build_lineage(original_models)["edges"]
        edge_source = "derived_in_memory_from_snapshot"
        issues.append({"reason": "saved_lineage_edges_missing", "action": "derived_in_memory_from_snapshot"})
    else:
        raw_edges, edge_source = [], "unavailable"
        issues.append({"reason": "saved_lineage_edges_missing", "action": "no_parent_edges_asserted"})
    edges, excluded = _confirmed_edges(raw_edges, catalog)
    from .lineage import _root_parent_ids
    roots = _root_parent_ids(catalog, edges)
    parents = defaultdict(set)
    for edge in edges:
        parents[edge["child_id"]].add(edge["parent_id"])

    models = []
    for model in original_models:
        mid = model["model_id"]
        hub, selection = model.get("hub") or {}, model.get("catalog_selection") or {}
        architecture_key, known = _architecture_key(model)
        project_rank, current_rank = _rank(selection.get("project_rank")), _rank(model.get("current_catalog_rank"))
        supported = model.get("supported_scenes") or [model["primary_scene"]]
        projected = {key: model.get(key) for key in ("model_id", "source_row", "primary_scene", "architecture_family",
                     "architecture_family_source", "architecture_family_confidence", "analysis_group_id", "lineage_family_id",
                     "lineage_confidence", "variant", "metadata_status", "snapshot_sha", "observed_at")}
        projected.update(supported_scenes=[scene for scene in SCENES if scene == model["primary_scene"] or scene in supported],
                         likes=_metric(hub.get("likes")), downloads=_metric(hub.get("downloads")),
                         project_rank=project_rank, current_catalog_rank=current_rank,
                         selection_rank=_rank(selection.get("rank")), selection_likes=_metric(selection.get("likes")),
                         selection_downloads=_metric(selection.get("downloads")), selection_observed_at=selection.get("ranking_observed_at"),
                         default_rank_basis="catalog_selection.project_rank" if project_rank is not None else
                                            "current_catalog_rank" if current_rank is not None else "likes_downloads_id_fallback",
                         architecture_key=architecture_key, architecture_known=known,
                         parent_ids=sorted(parents[mid], key=_id_key), root_parent_ids=roots[mid],
                         lineage_status="confirmed_parent" if parents[mid] else "unavailable" if edge_source == "unavailable" else "no_confirmed_parent",
                         recorded_parent_ids=model.get("parent_ids") or [], recorded_root_parent_ids=model.get("root_parent_ids") or [])
        models.append(projected)
    rankings = {mode: rank_model_ids(models, mode) for mode in RANK_MODES}
    default_positions = {mid: index for index, mid in enumerate(rankings["default"], 1)}
    for model in models:
        model["default_rank"] = default_positions[model["model_id"]]
    scene_top10 = {mode: scene_representatives(models, rankings[mode]) for mode in RANK_MODES}
    external_ids = sorted({edge["parent_id"] for edge in edges if not edge["in_catalog"]}, key=_id_key)
    metadata = {"model_count": len(models), "scene_counts": dict(Counter(model["primary_scene"] for model in models)),
                "rank_modes": list(RANK_MODES), "default_rank_basis_counts": dict(Counter(row["default_rank_basis"] for row in models)),
                "lineage_edge_source": edge_source, "input_lineage_edge_count": len(raw_edges), "confirmed_lineage_edge_count": len(edges),
                "excluded_lineage_edges": excluded, "external_ancestor_count": len(external_ids),
                "missing_likes": sum(row["likes"] is None for row in models), "missing_downloads": sum(row["downloads"] is None for row in models),
                "models_sha256": hashlib.sha256(models_path.read_bytes()).hexdigest(),
                "lineage_edges_sha256": hashlib.sha256(edges_path.read_bytes()).hexdigest() if edges_path.exists() else None,
                "numeric_sort_rule": "selected metric DESC; missing last; model_id casefold ASC then original ID ASC",
                "default_sort_rule": "catalog_selection.project_rank, else current_catalog_rank; unranked rows follow by likes/downloads/ID",
                "representative_rule": "first per exact architecture family within primary scene and selected ranking; unknown/unverified architecture unique per model",
                "writes_performed": False, "network_requested": False}
    return {"models": models, "scenes": list(SCENES), "default_order": rankings["default"], "rankings": rankings,
            "scene_top10": scene_top10, "lineage_edges": edges,
            "external_nodes": [{"model_id": mid, "in_catalog": False, "node_type": "external_ancestor"} for mid in external_ids],
            "catalog_metadata": metadata, "catalog_issues": issues}
