"""Fresh Hub selection, in-memory enrichment and the approved model workbook.

The caller owns a temporary work directory. Only the model snapshot, lineage
edges, and workbook are written there; no staged imports or duplicate snapshots
are produced. HTTP responses and immutable files use the explicit shared cache.
"""
from __future__ import annotations

from collections import Counter
from importlib import resources
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .catalog import SCENES, TASKS
from .collector import HubClient, collect_candidate_pool, collect_configs, collect_metadata
from .hot_catalog import select_hot_catalog
from .io_utils import utc_now, write_jsonl
from .lineage import build_lineage

RANKING_RULE = "likes DESC, downloads_30d DESC, model_id casefold ASC, model_id ASC; missing likes has no rank"
SELECTION_COLUMNS = (
    ("rank", "Hub 全局名次"), ("project_rank", "清单入选名次"),
    ("likes", "入选点赞"), ("downloads", "入选近30天下载"),
    ("ranking_observed_at", "入选观测时间"), ("sha", "入选SHA"),
    ("scope_decision", "范围判定"),
)


def load_scope_reviews():
    """Load the exact reviewed data shipped with an installed package."""
    resource = resources.files("model_analysis").joinpath("data").joinpath("scope_reviews.json")
    reviews = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(reviews, list):
        raise ValueError("Packaged scope reviews must be a list")
    return reviews


def _hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _models_from_roster(rows):
    models = []
    for number, row in enumerate(rows, 2):
        scene = row["scene"]
        review = row.get("verified_scope_review")
        models.append({
            "model_id": row["model_id"], "source_row": number, "primary_scene": scene,
            "supported_scenes": [scene], "legacy": row, "configs": {}, "sources": {}, "errors": [],
            "catalog_selection": {key: row.get(key) for key, _ in SELECTION_COLUMNS},
            "scene_review": review, "scene_source": "snapshot_review" if review else "primary_task",
            "scene_review_current_revision_verified": bool(review and review.get("sha") == row.get("sha")),
            "snapshot_sha": row.get("sha"), "observed_at": row.get("ranking_observed_at"),
            "metadata_status": "partial",
            "hub": {"id": row["model_id"], "sha": row.get("sha"), "pipeline_tag": row["pipeline_tag"],
                    "likes": row["likes"], "downloads": row["downloads"], "author": row.get("publisher"),
                    "library_name": row.get("library_name")},
        })
    return models


def _validate_models(models, expected_count):
    if expected_count is not None and len(models) != expected_count:
        raise ValueError(f"Expected {expected_count} models, found {len(models)}")
    seen = set()
    for model in models:
        mid = model.get("model_id")
        if not isinstance(mid, str) or "/" not in mid or mid.casefold() in seen:
            raise ValueError(f"Invalid or duplicate model_id: {mid}")
        if model.get("primary_scene") not in SCENES:
            raise ValueError(f"Unknown primary scene for {mid}")
        seen.add(mid.casefold())
    return {model["model_id"]: model for model in models}


def apply_current_ranks(models):
    def key(model):
        hub = model.get("hub") or {}
        likes, downloads = hub.get("likes"), hub.get("downloads")
        return (likes is None, -(likes or 0), downloads is None, -(downloads or 0),
                model["model_id"].casefold(), model["model_id"])
    for rank, model in enumerate(sorted(models, key=key), 1):
        model["current_catalog_rank"] = rank if (model.get("hub") or {}).get("likes") is not None else None
    return models


def annotate_supported_scenes(models):
    for model in models:
        hub = model.get("hub") or {}
        supported, evidence = {model["primary_scene"]}, []
        for tag in [hub.get("pipeline_tag"), *(hub.get("tags") or [])]:
            if isinstance(tag, str) and tag in TASKS and tag != "any-to-any":
                supported.add(TASKS[tag])
                evidence.append({"scene": TASKS[tag], "task_tag": tag, "source": "hub_declared_task"})
        model["supported_scenes"] = [scene for scene in SCENES if scene in supported]
        model["supported_scene_evidence"] = evidence
    return models


def choose_priorities(models, groups, per_scene=10):
    """Rank real group representatives, retaining distinct families per scene."""
    if not isinstance(per_scene, int) or isinstance(per_scene, bool) or per_scene < 1:
        raise ValueError("priority_per_scene must be a positive integer")
    by_id = {model["model_id"]: model for model in models}
    by_rep = {group["representative_id"]: group for group in groups}
    if not set(by_rep) <= set(by_id):
        raise ValueError("Group representative is outside the input catalog")
    family_counts = Counter((model["primary_scene"], model.get("architecture_family")) for model in models)
    result = []
    for scene in SCENES:
        candidates = [by_id[mid] for mid in by_rep if by_id[mid]["primary_scene"] == scene]
        candidates.sort(key=lambda row: (row.get("current_catalog_rank") is None,
                        row.get("current_catalog_rank") or 10**9, row["model_id"].casefold(), row["model_id"]))
        families = set()
        for model in candidates:
            family = model.get("architecture_family")
            if family in families:
                continue
            families.add(family)
            group = by_rep[model["model_id"]]
            result.append({"primary_scene": scene, "scene_priority": len(families),
                           "model_id": model["model_id"], "architecture_family": family,
                           "analysis_group_id": group["group_id"], "group_model_count": group["member_count"],
                           "family_model_count": family_counts[scene, family],
                           "likes": (model.get("hub") or {}).get("likes"),
                           "downloads": (model.get("hub") or {}).get("downloads"),
                           "current_catalog_rank": model.get("current_catalog_rank"), "observed_at": model.get("observed_at"),
                           "selection_reason": "组内按证据完整性、likes、downloads选代表；场景内按采集热度排序并保留不同架构家族。"})
            if len(families) >= per_scene:
                break
    return result


def _validate_priorities(models, priorities, groups):
    by_id = {model["model_id"]: model for model in models}
    by_group = {group["group_id"]: group for group in groups}
    known_ids, ranks = set(), set()
    for item in priorities:
        mid = item.get("model_id")
        if mid not in by_id or mid in known_ids:
            raise ValueError(f"Priority model is outside the catalog or repeated: {mid}")
        model = by_id[mid]
        for key in ("primary_scene", "architecture_family", "analysis_group_id", "current_catalog_rank"):
            if key in item and item[key] != model.get(key):
                raise ValueError(f"Stale priority {key} for {mid}; rerun lineage")
        for key in ("likes", "downloads"):
            if key in item and item[key] != (model.get("hub") or {}).get(key):
                raise ValueError(f"Stale priority {key} for {mid}; rerun lineage")
        if "observed_at" in item and item["observed_at"] != model.get("observed_at"):
            raise ValueError(f"Stale priority observation time for {mid}; rerun lineage")
        rank = item.get("scene_priority")
        rank_key = (model["primary_scene"], rank)
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or rank_key in ranks:
            raise ValueError(f"Invalid or duplicate scene priority for {mid}")
        group = by_group.get(model.get("analysis_group_id"))
        if group and group.get("representative_id") != mid:
            raise ValueError(f"Priority model is not its declared group representative: {mid}")
        member_count = sum(other.get("analysis_group_id") == model.get("analysis_group_id") for other in models)
        family_count = sum(other["primary_scene"] == model["primary_scene"] and
                           other.get("architecture_family") == model.get("architecture_family") for other in models)
        if (("group_model_count" in item and item["group_model_count"] != member_count) or
                ("family_model_count" in item and item["family_model_count"] != family_count)):
            raise ValueError(f"Stale priority member counts for {mid}; rerun lineage")
        known_ids.add(mid)
        ranks.add(rank_key)


def write_model_workbook(path, models, priorities, groups, *, expected_count=4000, selection_summary=None):
    """Write a validated in-memory roster; this creates exactly one workbook."""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    target = Path(path).resolve()
    _validate_models(models, expected_count)
    group_by_id = {group["group_id"]: group for group in groups}
    if len(group_by_id) != len(groups):
        raise ValueError("Duplicate group_id in groups.jsonl")
    for group in groups:
        members = group.get("model_ids", [])
        expected = {model["model_id"] for model in models if model.get("analysis_group_id") == group["group_id"]}
        if (set(members) != expected or len(members) != len(expected) or
                group.get("member_count") != len(expected) or group.get("representative_id") not in expected):
            raise ValueError(f"Stale or invalid group membership: {group['group_id']}")
    if groups and set(group_by_id) != {model.get("analysis_group_id") for model in models}:
        raise ValueError("groups.jsonl does not cover the fixed catalog")
    _validate_priorities(models, priorities, groups)
    priority_by_id = {item["model_id"]: item for item in priorities}
    counts = Counter(model.get("analysis_group_id") for model in models)
    workbook = Workbook()
    workbook.remove(workbook.active)

    def sheet(name, headers, rows):
        ws = workbook.create_sheet(name)
        ws.append(headers)
        for row_number, row in enumerate(rows, 2):
            values = [json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for value in row]
            ws.append([ILLEGAL_CHARACTERS_RE.sub("", value)[:32767] if isinstance(value, str) else value for value in values])
            # HF text is untrusted data, including strings starting with '='.
            for column in range(1, len(values) + 1):
                cell = ws.cell(row_number, column)
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="23445D")
        for index, header in enumerate(headers, 1):
            ws.column_dimensions[get_column_letter(index)].width = 34 if header in {"model_id", "组内代表模型", "架构家族", "选择理由", "说明"} else 22
        return ws

    rows = []
    captured = any("catalog_selection" in model for model in models)
    for model in models:
        mid = model["model_id"]
        hub, legacy = model.get("hub") or {}, model.get("legacy") or {}
        gid = model.get("analysis_group_id")
        rep = group_by_id.get(gid, {}).get("representative_id")
        priority = priority_by_id.get(mid, {})
        rows.append([model.get("source_row"), mid, "https://huggingface.co/" + quote(mid, safe="/"),
                     model["primary_scene"], model.get("supported_scenes", [model["primary_scene"]]),
                     legacy.get("sub_task_type") or hub.get("pipeline_tag"),
                     model.get("current_catalog_rank"), hub.get("likes"), hub.get("downloads"), model.get("observed_at"),
                     bool(priority), priority.get("scene_priority"), model.get("architecture_family"),
                     model.get("lineage_family_id"), gid, rep, mid == rep if rep else None, counts[gid],
                     model.get("variant"), model.get("parent_ids", []), model.get("root_parent_ids", []),
                     model.get("lineage_confidence"), model.get("architecture_family_source"),
                     model.get("metadata_status"), model.get("snapshot_sha"), len(model.get("configs") or {}),
                     len(model.get("errors") or []), legacy.get("Institution"), legacy.get("Model_Size_Gb")])
        if captured:
            rows[-1].extend((model.get("catalog_selection") or {}).get(key) for key, _ in SELECTION_COLUMNS)
    headers = ["清单行号" if captured else "原表行号", "model_id", "模型链接", "主场景", "支持场景", "任务标签", "采集热度排名",
                       "likes", "近30天下载", "元数据采集时间", "优先代表", "场景优先序", "架构家族", "谱系家族ID",
                       "配置分析组ID", "组内代表模型", "是否组内代表", "组内仓库数", "分支类型", "直接父模型", "根祖先模型",
                       "谱系置信度", "架构家族来源", "元数据状态", "快照SHA", "已采配置数", "采集问题数", "原表机构", "原表模型大小GB"]
    if captured:
        headers.extend(title for _, title in SELECTION_COLUMNS)
    sheet("模型清单", headers, rows)
    sheet("优先代表模型", ["主场景", "场景优先序", "model_id", "采集热度排名", "likes", "近30天下载", "架构家族",
                           "配置分析组ID", "组内仓库数", "同场景家族仓库数", "元数据采集时间", "选择理由"],
          [[item.get(key) for key in ("primary_scene", "scene_priority", "model_id", "current_catalog_rank", "likes", "downloads",
                                     "architecture_family", "analysis_group_id", "group_model_count", "family_model_count", "observed_at", "selection_reason")]
           for item in priorities])
    summary = {"schema_version": "1.0", "generated_at": utc_now(), "model_count": len(models),
               "priority_count": len(priorities), "scene_counts": dict(Counter(model["primary_scene"] for model in models)),
               "ranking_rule": RANKING_RULE, "ranking_time_basis": "metadata_observed_at; original selection stored separately",
               "priority_source": "in_memory_lineage_representatives", "workbook": str(target)}
    notes = [("模型总数", len(models)), ("优先代表数", len(priorities)),
             ("完整名单", "每个入选仓库恰好一行；按本次入选顺序保留。主场景计数不重复，支持场景可多选。"),
             ("热度排名", "基于元数据采集时点的 likes 降序、近30天下载降序；缺失热度排名留空。入选时排名另列保存。"),
             ("优先代表", "按组内证据完整性与采集热度选代表，各主场景最多保留10个不同架构家族。"),
             ("谱系与架构", "谱系家族基于可信祖先关系；架构家族可共享架构；配置分析组还区分尺寸、量化和实现。三者不等同。"),
             ("代表模型", "代表来自本次入选名单。分支仓库仍逐行保留并计入组内仓库数。"),
             ("范围", "本表只提供模型、谱系与优先级；不进行算子分析、计算图导出或权重下载。")]
    if captured:
        notes.append(("榜单选择", "按抓取时点赞、近30天下载和模型ID全局排序，在严格前20%内按顺位选满。入选列保留抓取时的名次和指标，采集热度列对应后续模型元数据。"))
    notes.extend(("主场景：" + scene, summary["scene_counts"].get(scene, 0)) for scene in SCENES)
    notes.extend((key, value) for key, value in summary.items() if key != "scene_counts")
    if selection_summary:
        for key in ("eligible_count", "selection_pool_count", "selected_count", "excluded_before_target", "replacements"):
            notes.append(("入选审计：" + key, selection_summary.get(key)))
    sheet("口径说明", ["字段", "说明"], notes)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + f".{os.getpid()}.tmp.xlsx")
    try:
        workbook.save(temporary)
        temporary.replace(target)
    finally:
        workbook.close()
        temporary.unlink(missing_ok=True)
    summary["workbook_sha256"] = _hash(target)
    return summary


def build_model_list(work_dir, *, expected_count=4000, workers=12, cache_dir=None):
    """Crawl a fresh full candidate census and build one selected model snapshot.

    The public census always uses a new temporary cache, so a repeated invocation
    cannot silently reuse an earlier selection. Metadata and SHA-pinned source
    files may reuse HubClient's explicit cache and its normal expiry rules.
    """
    if not isinstance(expected_count, int) or isinstance(expected_count, bool) or expected_count < 1:
        raise ValueError("expected_count must be a positive integer")
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 32:
        raise ValueError("workers must be between 1 and 32")
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    names = ("models.jsonl", "lineage_edges.jsonl", "model_list.xlsx")
    if any((work / name).exists() for name in names):
        raise ValueError("Model-list work directory already contains generated artifacts")
    reviews = load_scope_reviews()
    started_at = utc_now()
    with TemporaryDirectory(prefix=".candidate-pages-", dir=work) as pages:
        capture_client = HubClient(pages, workers=min(5, workers))
        capture = collect_candidate_pool(capture_client)
        capture_stats = dict(capture_client.stats)
    if not capture.get("census_complete") or set(capture["task_audit"]) != set(TASKS):
        raise ValueError("候选记录尚未覆盖全部主任务，无法计算严格前 20%。")
    candidates = {task: [] for task in TASKS}
    for row in capture["rows"]:
        candidates[row["source_task"]].append(row)
    roster = select_hot_catalog(candidates, target=expected_count, reviews=reviews, census_complete=True)
    capture_summary = {"source": "huggingface_hot_catalog", "started_at": started_at, "completed_at": utc_now(),
                       "target": expected_count, "capture": capture["summary"], "tasks": capture["task_audit"],
                       "selection": roster["audit"], "exclusions": roster["exclusions"], "selection_issues": roster["issues"]}
    models = _models_from_roster(roster["rows"])
    _validate_models(models, expected_count)
    del candidates, capture, roster
    cache = Path(cache_dir).expanduser() if cache_dir is not None else Path.home() / ".cache" / "model-analysis" / "hf"
    client = HubClient(cache, workers=workers)
    # Raw HTTP cache entries provide retry reuse. Full model snapshots are not
    # rewritten on every completed metadata task or batch of configuration files.
    collect_metadata(models, client)
    collect_configs(models, client)
    apply_current_ranks(annotate_supported_scenes(models))
    lineage = build_lineage(models)
    models = lineage["models"]
    priorities = choose_priorities(models, lineage["groups"])
    summary = write_model_workbook(work / "model_list.xlsx", models, priorities, lineage["groups"],
                                   expected_count=expected_count, selection_summary=capture_summary["selection"])
    write_jsonl(work / "models.jsonl", models)
    write_jsonl(work / "lineage_edges.jsonl", lineage["edges"])
    summary.update(models_path=str(work / "models.jsonl"), lineage_edges_path=str(work / "lineage_edges.jsonl"),
                   models_sha256=_hash(work / "models.jsonl"), lineage_edges_sha256=_hash(work / "lineage_edges.jsonl"),
                   catalog_capture=capture_summary,
                   collection_stats={"census": capture_stats, "metadata_and_files": dict(client.stats)})
    return summary

