"""Shared serialization and confirmed static-network result normalization.

These helpers do not collect models or run an analysis stage.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .network_operators import operator_for_api


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _digest_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _model_input(model):
    """Keep only input data used to choose and parse the configured implementation."""
    row = {key: model[key] for key in ("model_id", "primary_scene", "variant", "snapshot_sha", "resolved_model_id",
                                      "configs", "config_evidence", "observed_at") if key in model}
    row["legacy"] = {"sub_task_type": (model.get("legacy") or {}).get("sub_task_type")}
    hub = model.get("hub") or {}
    row["hub"] = {key: hub[key] for key in ("config", "library_name", "pipeline_tag", "siblings") if key in hub}
    row["sources"] = {name: item for name, item in (model.get("sources") or {}).items() if name.endswith(".py")}
    return row


def _network_model_result(model, roots, inferred, setup_issues):
    has_issues = bool(setup_issues or inferred.get("issues") or inferred.get("gaps"))
    scopes = inferred.get("scopes") or []
    completed = {(item["scope"].get("component"), item["scope"].get("entry_class"), item["scope"].get("entry_method"))
                 for item in scopes if isinstance(item.get("scope"), dict)
                 and (item.get("coverage") or {}).get("status") == "resolved_static_paths"}
    result_rows = {}
    dropped = 0
    for row in inferred.get("counts") or []:
        if row.get("basis") not in {None, "network_forward", "pytorch_network"}:
            continue
        raw = row.get("raw_api") or row.get("raw_op")
        canonical = row.get("operator") or row.get("common_op")
        count = row.get("count")
        if not isinstance(raw, str) or not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            continue
        operator = operator_for_api(raw, explicit_dtype=canonical == "Convert")
        if not operator or (canonical and canonical != operator):
            dropped += 1
            continue
        embedded_scope = str(row.get("scope") or "")
        if "reference" in embedded_scope or "graph" in embedded_scope or "callsite" in embedded_scope:
            continue
        component = row.get("component") or "model"
        entry = row.get("entry") or row.get("entry_id") or row.get("entry_method") or row.get("method") or "forward"
        if not isinstance(entry, str):
            entry = _json(entry)
        if row.get("entry_class") and "." not in entry:
            entry = f"{row['entry_class']}.{entry}"
        full = (row.get("entry_resolved") is True or row.get("entry_complete") is True
                or (component, row.get("entry_class"), row.get("entry_method")) in completed)
        root_component = component == "model"
        scope = (("configured_entry" if root_component else "component_entry") if full else
                 ("resolved_entry_subset" if root_component else "resolved_component_subset"))
        key = (component, entry, scope, raw)
        # Evidence has already served source resolution. Only the counting
        # identity and value need to cross the worker-process boundary.
        record = (component, entry, scope, raw, operator, count, None, None)
        # The evaluator emits already expanded API totals per entry. Repeated
        # routes to the same entry are equivalent evidence, not extra uses.
        if key in result_rows and result_rows[key] and result_rows[key][5] != count:
            result_rows[key] = None
            has_issues = True
        else:
            result_rows.setdefault(key, record)
    records = [record for record in result_rows.values() if record is not None]
    return {"has_issues": has_issues or bool(dropped), "rows": records}
