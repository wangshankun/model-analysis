"""Conservative expansion of declared constructor structure, without execution.

This extends the shared AST expression interpreter with exact installed
AutoModel mappings and source-backed literal configuration preparation.
Unknown branches and dynamic factories remain unresolved.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from functools import lru_cache

from .definition_counts import _Definitions, _Instance, _UNKNOWN
from .source_resolver import _auto_mappings, _class_index, package_loader


@lru_cache(maxsize=1)
def _configuration_mappings():
    result = {}
    # Newer Transformers versions keep the same literal registry in a
    # dedicated auto_mappings module, imported by configuration_auto.
    for module in ("transformers.models.auto.auto_mappings", "transformers.models.auto.configuration_auto"):
        source = package_loader(module)
        if not source:
            continue
        for node in ast.parse(source["text"]).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG_MAPPING_NAMES" for t in node.targets):
                value = node.value.args[0] if isinstance(node.value, ast.Call) and node.value.args else node.value
                try:
                    result.update(dict(ast.literal_eval(value)))
                except (TypeError, ValueError, SyntaxError):
                    pass
    return result


@lru_cache(maxsize=256)
def _class_source(name):
    modules = _class_index("transformers").get(name, ())
    if len(modules) != 1:
        return None
    source = package_loader(modules[0])
    if source:
        for node in ast.parse(source["text"]).body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                return source, node
    return None


def _literal_config_expr(node, config):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id == "self":
        return config
    if isinstance(node, ast.Attribute):
        parent = _literal_config_expr(node.value, config)
        return parent.get(node.attr, _UNKNOWN) if isinstance(parent, dict) else _UNKNOWN
    if isinstance(node, ast.Subscript):
        parent, key = _literal_config_expr(node.value, config), _literal_config_expr(node.slice, config)
        return parent.get(key, _UNKNOWN) if isinstance(parent, dict) and isinstance(key, str) else _UNKNOWN
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) == 2 and isinstance(node.args[1], ast.Name) and node.args[1].id == "dict":
            value = _literal_config_expr(node.args[0], config)
            return isinstance(value, dict) if value is not _UNKNOWN else _UNKNOWN
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and 1 <= len(node.args) <= 2:
            parent = _literal_config_expr(node.func.value, config)
            key = _literal_config_expr(node.args[0], config)
            default = _literal_config_expr(node.args[1], config) if len(node.args) == 2 else None
            if isinstance(parent, dict) and isinstance(key, str):
                return parent.get(key, default)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        a, b = _literal_config_expr(node.left, config), _literal_config_expr(node.comparators[0], config)
        if a is not _UNKNOWN and b is not _UNKNOWN:
            if isinstance(node.ops[0], (ast.Eq, ast.Is)):
                return a == b
            if isinstance(node.ops[0], (ast.NotEq, ast.IsNot)):
                return a != b
    return _UNKNOWN


def _literal_type_rewrites(statements, config, source, evidence):
    """Read explicit guarded model_type compatibility assignments only."""
    for node in statements:
        if isinstance(node, ast.If):
            result = _literal_config_expr(node.test, config)
            if isinstance(result, bool):
                _literal_type_rewrites(node.body if result else node.orelse, config, source, evidence)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if not (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "model_type" and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)):
                continue
            parent = _literal_config_expr(target.value, config)
            if isinstance(parent, dict) and parent.get("model_type") != node.value.value:
                old = parent.get("model_type")
                parent["model_type"] = node.value.value
                evidence.append({"reason": "explicit_configuration_compatibility_assignment",
                                 "from": old, "to": node.value.value, "line": node.lineno,
                                 "module": source["module"], "url": source.get("url"),
                                 "source_sha256": source.get("source_sha256") or source.get("sha")})


@lru_cache(maxsize=1)
def _num_labels_property_evidence():
    source = package_loader("transformers.configuration_utils")
    if not source:
        return None
    for node in ast.walk(ast.parse(source["text"])):
        if isinstance(node, ast.FunctionDef) and node.name == "num_labels" and any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list):
            for item in ast.walk(node):
                if (isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id == "len"
                        and len(item.args) == 1 and isinstance(item.args[0], ast.Attribute)
                        and isinstance(item.args[0].value, ast.Name) and item.args[0].value.id == "self"
                        and item.args[0].attr == "id2label"):
                    return {"reason": "installed_num_labels_property_from_id2label", "module": source["module"],
                            "url": source.get("url"), "line": node.lineno,
                            "source_sha256": source.get("source_sha256") or source.get("sha")}
    return None


def prepare_config(config):
    """Return an independent config plus precise source-backed changes/gaps."""
    result, evidence, gaps = deepcopy(config), [], []
    name = _configuration_mappings().get(result.get("model_type"))
    declared = _class_source(name) if isinstance(name, str) else None
    if declared:
        source, cls = declared
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in {"__init__", "__post_init__"}:
                _literal_type_rewrites(fn.body, result, source, evidence)
    # A count may be inferred only from the actual installed property. A
    # conflicting explicit value is not silently overwritten or trusted.
    labels = result.get("id2label")
    if isinstance(labels, dict) and labels:
        property_evidence = _num_labels_property_evidence()
        if property_evidence and result.get("num_labels") in (None, len(labels)):
            if result.get("num_labels") is None:
                result["num_labels"] = len(labels)
                evidence.append({**property_evidence, "value": len(labels)})
        elif property_evidence and result.get("num_labels") != len(labels):
            result.pop("num_labels", None)
            gaps.append("conflicting_num_labels_and_id2label_count")
    return result, evidence, gaps


class ExpandedDefinitions(_Definitions):
    """Configuration-aware bindings shared by the network constructor resolver."""

    def __init__(self, loader, limit=1200):
        super().__init__(loader, limit)
        self.custom_instances = []
        self.mapping_evidence = []

    def evaluate(self, node, env, source):
        if isinstance(node, ast.Slice):
            values = [self.evaluate(part, env, source) if part is not None else None
                      for part in (node.lower, node.upper, node.step)]
            if all(v is None or isinstance(v, int) and not isinstance(v, bool) for v in values) and values[2] != 0:
                return slice(*values)
            return _UNKNOWN
        if isinstance(node, ast.Call):
            name = self.symbol(node.func, source)
            if isinstance(node.func, ast.Name) and node.func.id == "hasattr" and len(node.args) == 2:
                obj, attr = [self.evaluate(arg, env, source) for arg in node.args]
                if isinstance(obj, dict) and isinstance(attr, str):
                    # True is certain; a missing JSON key may be a config-class
                    # default/property, so False would be an unsafe assumption.
                    return True if attr in obj else _UNKNOWN
            if (name and name.startswith("transformers.") and name.endswith(".AutoModel.from_config")):
                args = [self.evaluate(arg, env, source) for arg in node.args]
                config = args[0] if args else next((self.evaluate(kw.value, env, source) for kw in node.keywords if kw.arg == "config"), _UNKNOWN)
                if not isinstance(config, dict) or not isinstance(config.get("model_type"), str):
                    self.gaps.add("automodel_config_model_type_unresolved")
                    return _UNKNOWN
                if config.get("auto_map"):
                    self.gaps.add("nested_automodel_remote_override_unresolved")
                    return _UNKNOWN
                model_type = config["model_type"]
                target = _auto_mappings().get("MODEL_MAPPING_NAMES", {}).get(model_type)
                modules = _class_index("transformers").get(target, ()) if isinstance(target, str) else ()
                if len(modules) != 1:
                    self.gaps.add("automodel_mapping_unresolved:" + model_type)
                    return _UNKNOWN
                mapping_source = package_loader("transformers.models.auto.modeling_auto") or {}
                item = {"reason": "installed_exact_automodel_mapping", "model_type": model_type,
                        "class_name": target, "module": modules[0], "mapping": "MODEL_MAPPING_NAMES",
                        "url": mapping_source.get("url"), "revision": mapping_source.get("revision"),
                        "source_sha256": mapping_source.get("source_sha256") or mapping_source.get("sha")}
                if item not in self.mapping_evidence:
                    self.mapping_evidence.append(item)
                return _Instance(modules[0] + "." + target, [config], {})
            if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                obj = self.evaluate(node.func.value, env, source)
                args = [self.evaluate(arg, env, source) for arg in node.args]
                if isinstance(obj, dict) and 1 <= len(args) <= 2 and isinstance(args[0], str):
                    return obj.get(args[0], args[1] if len(args) == 2 else None)
        return super().evaluate(node, env, source)
