"""Build evidence-backed lineage and conservative static-analysis groups.

This module is deliberately offline.  A shared ancestor is evidence of lineage,
not evidence that two repositories have the same operators or tensor shapes.
"""
from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
import hashlib
import json
import re
from typing import Any


_REPO = r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*"
_RELATIONS = {"adapter", "finetune", "quantized", "merge", "distillation"}
_IGNORED_CONFIG_KEYS = {
    "_name_or_path", "name_or_path", "transformers_version", "_diffusers_version",
    "_commit_hash", "finetuning_task", "id2label", "label2id", "task_specific_params",
    "model_name", "model_name_or_path", "base_model_name_or_path",
}
_SHAPE_KEYS = {
    "hidden_size", "hidden_sizes", "d_model", "embed_dim", "embed_dims", "dim",
    "block_out_channels", "out_channels", "intermediate_size", "projection_dim",
    "n_embd", "num_channels", "in_channels", "channels", "image_size",
}
_DEPTH_KEYS = {
    "num_hidden_layers", "num_layers", "n_layer", "depth", "depths",
    "layers_per_block", "num_transformer_layers", "transformer_layers_per_block",
    "num_layers_per_block", "layers", "encoder_layers", "decoder_layers",
}
_COMPONENTS = {
    "text_encoder", "text_encoder_2", "text_encoder_3", "vision_encoder",
    "vision_tower", "vae", "unet", "transformer", "decoder", "encoder",
    "tokenizer", "tokenizer_2", "scheduler", "image_encoder", "controlnet",
}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else ([] if value is None else [value])


def _repo(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = re.sub(r"^https?://huggingface\.co/", "", value.strip()).strip("/`")
    return value if re.fullmatch(_REPO, value) else None


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()[:16]


def _clean_config(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {k: _clean_config(v) for k, v in sorted(value.items())
                   if k not in _IGNORED_CONFIG_KEYS}
        # Transformers can derive num_labels from id2label even when the config
        # omits an explicit count.  Label text is irrelevant; head width is not.
        for key in ("id2label", "label2id"):
            if isinstance(value.get(key), dict):
                cleaned[f"__{key}_count"] = len(value[key])
        return cleaned
    if isinstance(value, list):
        return [_clean_config(v) for v in value]
    return value


def _all_keys(value: Any) -> set[str]:
    if not isinstance(value, dict):
        return set()
    return set(value).union(*(_all_keys(v) for v in value.values() if isinstance(v, dict)))


def _url(model: dict, filename: str) -> str:
    source = (model.get("sources") or {}).get(filename) or {}
    if isinstance(source, dict) and source.get("url"):
        return source["url"]
    sha = model.get("snapshot_sha") or "main"
    return f"https://huggingface.co/{model['model_id']}/blob/{sha}/{filename}"


def _configs(model: dict) -> dict[str, dict]:
    result = {name: value for name, value in (model.get("configs") or {}).items()
              if isinstance(value, dict)}
    hub = model.get("hub") or {}
    if "config.json" not in result and isinstance(hub.get("config"), dict):
        result["config.json"] = hub["config"]
    return result


def _readmes(model: dict):
    for name, source in (model.get("sources") or {}).items():
        if name.lower().endswith(("readme.md", "readme.markdown")) and isinstance(source, dict):
            yield name, source.get("text") or ""


def _extract_edges(model: dict, catalog: dict[str, str]) -> list[dict]:
    """Retain conflicting evidence rather than inventing a single true parent."""
    hub = model.get("hub") or {}
    card = hub.get("cardData") or {}
    observations: list[dict] = []

    def add(parent, relation, confidence, source, filename="README.md", excerpt=""):
        parent = _repo(parent)
        if not parent:
            return
        parent = catalog.get(parent.casefold(), parent)
        observations.append({
            "parent_id": parent, "child_id": model["model_id"],
            "relation": relation, "confidence": confidence, "source": source,
            "evidence_url": _url(model, filename), "excerpt": excerpt[:500],
        })

    for base in _list(hub.get("baseModels")):
        if not isinstance(base, dict):
            continue
        relation = base.get("relation")
        relation = relation if relation in _RELATIONS else "derived"
        for parent in _list(base.get("models")):
            add(parent.get("id") if isinstance(parent, dict) else parent,
                relation, "high", "hub.baseModels")
    relation = card.get("base_model_relation")
    relation = relation if relation in _RELATIONS else "derived"
    for parent in _list(card.get("base_model")):
        add(parent, relation, "high", "hub.cardData.base_model")
    for tag in hub.get("tags") or []:
        if not isinstance(tag, str) or not tag.startswith("base_model:"):
            continue
        parts = tag.split(":", 2)
        relation = parts[1] if len(parts) == 3 and parts[1] in _RELATIONS else "derived"
        add(parts[-1], relation, "high", "hub.tags.base_model")
    for filename, config in _configs(model).items():
        if filename.endswith("adapter_config.json"):
            add(config.get("base_model_name_or_path"), "adapter", "high",
                "adapter_config.base_model_name_or_path", filename)
        elif "/" in filename:
            # A pipeline's component provenance is not its inheritance parent.
            add(config.get("_name_or_path"), "component", "medium",
                "component_config._name_or_path", filename)

    reference = rf"(?:\[([^\]]+)\]\(https?://huggingface\.co/({_REPO})/?\)|https?://huggingface\.co/({_REPO})|`({_REPO})`|({_REPO}))"
    prefix = (r"(?:^\s*[-*]?\s*(?:base(?:[_ ]+model)?|fine[- ]?tuned\s+from|"
              r"quantized\s+from|distilled\s+from)\s*[:：]\s*|"
              r"\b(?:fine[- ]?tuned|quantized|converted|distilled)\s+from\s+|"
              r"\bis\s+(?:a|an)\s+(?:fine[- ]?tuned|quantized|GGUF)\s+"
              r"(?:version|variant|conversion)\s+of\s+)")
    explicit = re.compile(prefix + reference, re.I)
    component = re.compile(r"^\s*[-*]?\s*(text[_ -]encoder(?:_[23])?|vision[_ -](?:encoder|tower)|vae|unet|image[_ -]encoder|controlnet)\s*[:：]\s*" + reference, re.I)
    for filename, text in _readmes(model):
        fenced = False
        for line in text.splitlines():
            if line.strip().startswith(("```", "~~~")):
                fenced = not fenced
                continue
            if fenced:
                continue
            match = explicit.search(line)
            if match:
                parent = next((v.rstrip(".") for v in match.groups()[1:] if _repo(v)), None)
                low = match.group(0).lower()
                relation = ("quantized" if "quantiz" in low or "gguf" in low else
                            "distillation" if "distill" in low else
                            "finetune" if re.search(r"fine[- ]?tun", low) else "derived")
                add(parent, relation, "medium", "readme.explicit_parent", filename, line)
            match = component.search(line)
            if match:
                parent = next((v.rstrip(".") for v in match.groups()[2:] if _repo(v)), None)
                add(parent, "component", "medium", "readme.component", filename, line)

    # Combine corroborating observations, while retaining incompatible relations.
    merged = {}
    for item in observations:
        key = (item["parent_id"].casefold(), item["relation"])
        evidence = {k: item[k] for k in ("source", "evidence_url", "excerpt")}
        if key not in merged:
            merged[key] = {**item, "evidence": [evidence], "in_catalog": key[0] in catalog,
                           "cycle": False, "conflict": False}
        else:
            edge = merged[key]
            if evidence not in edge["evidence"]:
                edge["evidence"].append(evidence)
            if item["confidence"] == "high":
                edge["confidence"] = "high"
    relations = defaultdict(set)
    for edge in merged.values():
        if edge["relation"] not in {"component", "derived"}:
            relations[edge["parent_id"].casefold()].add(edge["relation"])
    for edge in merged.values():
        edge["conflict"] = len(relations[edge["parent_id"].casefold()]) > 1
    return list(merged.values())


def _variant(model: dict, edges: list[dict], configs: dict) -> str:
    relations = {edge["relation"] for edge in edges if edge["relation"] != "component"}
    adapter = next((c for f, c in configs.items() if f.endswith("adapter_config.json")), None)
    merged = (adapter or {}).get("merged", (model.get("hub") or {}).get("adapter_merged"))
    name = model["model_id"].split("/")[-1]
    if adapter is not None or "adapter" in relations or re.search(r"(?:^|[-_.])(?:lora|lycoris|locon)(?:$|[-_.])", name, re.I):
        return "adapter_merged" if merged is True else "adapter_unmerged" if merged is False or adapter is not None else "adapter_unknown"
    if "quantized" in relations or any(c.get("quantization_config") for c in configs.values()):
        return "quantized"
    tags = " ".join(str(t) for t in (model.get("hub") or {}).get("tags", []))
    if re.search(r"\b(?:gguf|ggml|gptq|awq|bitsandbytes)\b", tags, re.I) or re.search(r"(?:^|[-_.])(?:gguf|ggml|gptq|awq|int[248]|fp[48]|[248]bit)(?:$|[-_.])", name, re.I):
        return "quantized"
    for relation in ("merge", "distillation", "finetune"):
        if relation in relations:
            return relation
    return "base" if configs else "unknown"


def _description(model: dict, edges: list[dict]) -> tuple[str, str, str, int]:
    configs = _configs(model)
    variant = _variant(model, edges, configs)
    descriptors = []
    component_classes = []
    structural = {}
    complete = True
    shape_count = 0
    for filename, config in sorted(configs.items()):
        if filename.endswith("adapter_config.json"):
            structural[filename] = _clean_config(config)
            continue
        basename = filename.rsplit("/", 1)[-1]
        if basename not in {"config.json", "model_index.json", "scheduler_config.json"}:
            continue
        role = filename.rsplit("/", 1)[0] if "/" in filename else "model"
        names = [str(v) for v in _list(config.get("architectures")) if isinstance(v, str)]
        identity = config.get("model_type") or config.get("_class_name")
        if identity:
            names.insert(0, str(identity))
        for key in ("text_config", "vision_config", "audio_config"):
            nested = config.get(key)
            if isinstance(nested, dict) and nested.get("model_type"):
                names.append(f"{key}={nested['model_type']}")
        if names:
            descriptors.append(role + ":" + "+".join(dict.fromkeys(names)))
        if basename == "model_index.json":
            for component, spec in sorted(config.items()):
                if component in _COMPONENTS and isinstance(spec, list) and len(spec) == 2:
                    component_classes.append(f"{component}={spec[0]}.{spec[1]}")
                    if component not in {"scheduler", "tokenizer", "tokenizer_2"} and spec[1]:
                        if f"{component}/config.json" not in configs:
                            complete = False
        keys = _all_keys(config)
        has_shape = bool(keys & _SHAPE_KEYS) and bool(keys & _DEPTH_KEYS)
        if has_shape:
            shape_count += 1
        elif basename == "config.json":
            complete = False
        structural[filename] = _clean_config(config)
    if not descriptors:
        legacy_structure = (model.get("legacy") or {}).get("Structure")
        family = f"unverified:{legacy_structure}" if legacy_structure else f"unknown:{model['model_id']}"
    else:
        family = " | ".join(descriptors + component_classes)

    hub = model.get("hub") or {}
    library = hub.get("library_name") or (hub.get("cardData") or {}).get("library_name")
    source_hashes = {
        path: hashlib.sha256(source["text"].encode()).hexdigest()
        for path, source in (model.get("sources") or {}).items()
        if path.endswith(".py") and isinstance(source, dict) and isinstance(source.get("text"), str)
    }
    custom = any(c.get("auto_map") for c in configs.values())
    known_library = library in {"transformers", "diffusers", "timm"}
    implementation_known = bool(source_hashes) or (known_library and not custom)
    complete = complete and shape_count > 0 and bool(descriptors) and implementation_known
    if variant == "adapter_unknown":
        complete = False
    if variant == "quantized" and not any(c.get("quantization_config") for c in configs.values()):
        complete = False
    # Canonical graphs of full-weight fine-tunes can be shared; quantization and
    # adapter state must remain explicit even with identical base architecture.
    execution_variant = "base" if variant in {"base", "finetune", "merge"} else variant
    fingerprint = {
        "family": family, "configs": structural, "variant": execution_variant,
        "library": library, "source_hashes": source_hashes,
        "primary_scene": model.get("primary_scene"),
    }
    if variant.startswith("adapter_"):
        fingerprint["adapter_bases"] = sorted({e["parent_id"] for e in edges if e["relation"] == "adapter"})
    if not complete:
        fingerprint["unverified_repository"] = model["model_id"].casefold()
    confidence = "high" if complete else "unverified"
    quality = shape_count * 100 + len(structural) * 5 + len(source_hashes)
    return family, "ag_" + _digest(fingerprint), confidence, quality


def _mark_cycles(edges: list[dict]) -> list[list[str]]:
    """Iterative Kosaraju avoids recursion depth failures on long Hub lineages."""
    graph, reverse = defaultdict(set), defaultdict(set)
    for edge in edges:
        if edge["relation"] in {"component", "candidate"}:
            continue
        parent, child = edge["parent_id"], edge["child_id"]
        graph[parent].add(child)
        graph.setdefault(child, set())
        reverse[child].add(parent)
        reverse.setdefault(parent, set())
    seen, finish = set(), []
    for start in sorted(graph):
        if start in seen:
            continue
        stack = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                finish.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((child, False) for child in sorted(graph[node], reverse=True) if child not in seen)
    components, assigned = [], {}
    for start in reversed(finish):
        if start in assigned:
            continue
        members, stack = [], [start]
        index = len(components)
        while stack:
            node = stack.pop()
            if node in assigned:
                continue
            assigned[node] = index
            members.append(node)
            stack.extend(reverse[node] - assigned.keys())
        components.append(sorted(members))
    cyclic = {i for i, members in enumerate(components)
              if len(members) > 1 or (members and members[0] in graph[members[0]])}
    for edge in edges:
        if edge["relation"] not in {"component", "candidate"}:
            i = assigned.get(edge["parent_id"])
            edge["cycle"] = i in cyclic and i == assigned.get(edge["child_id"])
    return [components[i] for i in sorted(cyclic)]


def _root_parent_ids(catalog: dict[str, str], edges: list[dict]) -> dict[str, list[str]]:
    """Resolve terminal ancestors iteratively, without treating cycles as ancestry.

    Roots with no usable parent edge include themselves.  External parents are
    terminal evidence nodes, never additional catalog members.  Case-insensitive
    node keys make the resulting family identity independent of Hub ID spelling.
    """
    names = dict(catalog)
    parents, children = defaultdict(set), defaultdict(set)
    for edge in edges:
        if (edge["relation"] in {"component", "candidate"}
                or edge.get("confidence") not in {"high", "medium"}
                or edge.get("cycle") or edge.get("conflict")):
            continue
        parent, child = edge["parent_id"].casefold(), edge["child_id"].casefold()
        names.setdefault(parent, edge["parent_id"])
        names.setdefault(child, edge["child_id"])
        parents[child].add(parent)
        children[parent].add(child)
    pending = {key: len(parents[key]) for key in names}
    queue = deque(sorted(key for key, count in pending.items() if count == 0))
    roots: dict[str, set[str]] = {}
    while queue:
        node = queue.popleft()
        if not parents[node]:
            roots[node] = {node}
        else:
            roots[node] = set().union(*(roots[parent] for parent in parents[node]))
        for child in sorted(children[node]):
            pending[child] -= 1
            if pending[child] == 0:
                queue.append(child)
    # _mark_cycles already removes every cyclic edge.  The defensive fallback
    # keeps unexpected malformed input isolated rather than guessing ancestors.
    return {name: [names[root] for root in sorted(roots.get(key, {key}))]
            for key, name in catalog.items()}


def _has_architecture_evidence(model: dict) -> bool:
    def explicit(value):
        return isinstance(value, dict) and (
            bool(value.get("architectures") or value.get("model_type") or value.get("_class_name"))
            or any(explicit(child) for child in value.values() if isinstance(child, dict)))
    return any(explicit(config) for name, config in _configs(model).items()
               if name.endswith(("config.json", "model_index.json"))
               and not name.endswith("adapter_config.json"))


def _inherit_architecture_labels(models: list[dict], by_child: dict[str, list[dict]]) -> None:
    """Infer a display label from a verified parent, never an execution group.

    Only parents with their own current configuration evidence can supply a
    label.  This deliberately does not bootstrap another inference in a chain.
    """
    by_id = {model["model_id"]: model for model in models}
    explicit_parents = {model["model_id"] for model in models
                        if model["architecture_family_source"] == "configuration"}
    for model in models:
        family = model["architecture_family"]
        variant = model["variant"]
        if (not family.startswith(("unknown:", "unverified:"))
                or _has_architecture_evidence(model)
                or not (variant in {"quantized", "finetune"} or variant.startswith("adapter_"))):
            continue
        own_edges = by_child[model["model_id"]]
        if any(edge["relation"] == "component" for edge in own_edges):
            continue
        parents = [edge for edge in own_edges if edge["relation"] not in {"component", "candidate"}]
        parent_ids = {edge["parent_id"] for edge in parents}
        if (len(parent_ids) != 1 or any(edge["confidence"] != "high" or edge["cycle"]
                                      or edge["conflict"] or edge["relation"] == "distillation"
                                      for edge in parents)):
            continue
        parent_id = next(iter(parent_ids))
        if parent_id not in explicit_parents:
            continue
        parent = by_id[parent_id]
        model.update(architecture_family=parent["architecture_family"],
                     architecture_family_source="parent_metadata_inference",
                     architecture_family_confidence="medium",
                     architecture_family_parent_id=parent_id)


def build_lineage(models: list[dict]) -> dict:
    """Return one analysis assignment per input model, preserving input fields."""
    enriched = deepcopy(models)
    catalog = {m["model_id"].casefold(): m["model_id"] for m in enriched}
    if len(catalog) != len(enriched):
        raise ValueError("Model IDs must be unique, ignoring case")
    edges, issues, by_child = [], [], defaultdict(list)
    for model in enriched:
        found = _extract_edges(model, catalog)
        edges.extend(found)
        by_child[model["model_id"]].extend(found)
    # Name-only candidates are bounded, explicit, and never justify grouping.
    slugs = defaultdict(list)
    for model in enriched:
        slugs[model["model_id"].split("/")[-1].casefold()].append(model["model_id"])
    suffix = re.compile(r"[-_.](?:gguf|gptq|awq|lora|int[248]|fp[48]|[248]bit)(?:[-_.].*)?$", re.I)
    for model in enriched:
        if any(e["relation"] != "component" for e in by_child[model["model_id"]]):
            continue
        slug = model["model_id"].split("/")[-1]
        stripped = suffix.sub("", slug).casefold()
        if stripped == slug.casefold():
            continue
        for parent in slugs.get(stripped, [])[:5]:
            if parent == model["model_id"]:
                continue
            edge = {"parent_id": parent, "child_id": model["model_id"],
                    "relation": "candidate", "confidence": "low", "source": "repository_name",
                    "evidence_url": f"https://huggingface.co/{model['model_id']}",
                    "in_catalog": True, "cycle": False, "conflict": False,
                    "evidence": [], "excerpt": slug}
            edges.append(edge)
            by_child[model["model_id"]].append(edge)
    for members in _mark_cycles(edges):
        issues.append({"type": "lineage_cycle", "model_ids": members})
    for edge in edges:
        if edge["conflict"]:
            issues.append({"type": "relation_conflict", "model_id": edge["child_id"],
                           "parent_id": edge["parent_id"], "relation": edge["relation"]})

    roots = _root_parent_ids(catalog, edges)
    grouped, descriptions = defaultdict(list), {}
    for model in enriched:
        own_edges = by_child[model["model_id"]]
        family, group, confidence, quality = _description(model, own_edges)
        parents = [e for e in own_edges if e["relation"] not in {"component", "candidate"}]
        lineage_confidence = ("conflict" if any(e["cycle"] or e["conflict"] for e in parents) else
                              "high" if parents and all(e["confidence"] == "high" for e in parents) else
                              "medium" if parents else "low" if own_edges else "unknown")
        model.update(architecture_family=family, analysis_group_id=group,
                     variant=_variant(model, own_edges, _configs(model)),
                     parent_ids=sorted({e["parent_id"] for e in parents}),
                     lineage_confidence=lineage_confidence,
                     root_parent_ids=roots[model["model_id"]],
                     lineage_family_id="lf_" + _digest(sorted({root.casefold() for root in roots[model["model_id"]]})),
                     architecture_family_source=("unknown" if family.startswith("unknown:") else
                                                 "legacy_structure" if family.startswith("unverified:") else "configuration"),
                     architecture_family_confidence=("unknown" if family.startswith("unknown:") else
                                                     "low" if family.startswith("unverified:") else "high"))
        grouped[group].append(model)
        descriptions[model["model_id"]] = (confidence, quality)
        if confidence == "unverified":
            issues.append({"type": "unverified_analysis_group", "model_id": model["model_id"],
                           "reason": "Insufficient structural configuration or implementation identity; kept separate"})

    _inherit_architecture_labels(enriched, by_child)

    def rank(model):
        hub = model.get("hub") or {}
        def metric(name):
            value = hub.get(name)
            return float(value) if isinstance(value, (int, float)) and value >= 0 else -1
        return (-descriptions[model["model_id"]][1], -metric("likes"), -metric("downloads"),
                model["model_id"].casefold(), model["model_id"])

    groups, representatives = [], []
    for group, members in sorted(grouped.items()):
        representative = min(members, key=rank)
        representatives.append(representative)
        groups.append({
            "group_id": group, "architecture_family": representative["architecture_family"],
            "model_ids": sorted(m["model_id"] for m in members),
            "representative_id": representative["model_id"], "member_count": len(members),
            "primary_scene": representative.get("primary_scene"),
            "primary_scenes": sorted({m.get("primary_scene", "unknown") for m in members}),
            "confidence": descriptions[representative["model_id"]][0],
        })
    edges.sort(key=lambda e: (e["child_id"], e["parent_id"], e["relation"]))
    return {"models": enriched, "edges": edges, "groups": groups,
            "representatives": representatives, "issues": issues}
