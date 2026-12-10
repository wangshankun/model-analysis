"""Resolve declared implementation entrypoints using source text only.

Package indexes and source caches are shared across the catalog.  No model module
is imported, no repository code is executed, and optional repository reads are
restricted to exact declared paths in that snapshot's file listing.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
import hashlib
from importlib import metadata
from pathlib import Path
import re
from typing import Callable


_PACKAGES = {"transformers", "diffusers"}
_MODULE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\Z")
_CLASS = re.compile(r"^class\s+([A-Za-z_]\w*)\s*[:(]", re.M)
_MAX_PACKAGE_BYTES = 3_000_000
_AUTO_TASKS = {
    "image-classification": ["MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES"],
    "video-classification": ["MODEL_FOR_VIDEO_CLASSIFICATION_MAPPING_NAMES"],
    "object-detection": ["MODEL_FOR_OBJECT_DETECTION_MAPPING_NAMES"],
    "zero-shot-object-detection": ["MODEL_FOR_ZERO_SHOT_OBJECT_DETECTION_MAPPING_NAMES"],
    "depth-estimation": ["MODEL_FOR_DEPTH_ESTIMATION_MAPPING_NAMES"],
    "mask-generation": ["MODEL_FOR_MASK_GENERATION_MAPPING_NAMES"],
    "image-segmentation": ["MODEL_FOR_IMAGE_SEGMENTATION_MAPPING_NAMES", "MODEL_FOR_SEMANTIC_SEGMENTATION_MAPPING_NAMES"],
    "image-text-to-text": ["MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES"],
    "video-text-to-text": ["MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES"],
    "image-to-text": ["MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES"],
    "visual-question-answering": ["MODEL_FOR_VISUAL_QUESTION_ANSWERING_MAPPING_NAMES"],
    "document-question-answering": ["MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING_NAMES"],
    "image-feature-extraction": ["MODEL_MAPPING_NAMES"],
    "text-generation": ["MODEL_FOR_CAUSAL_LM_MAPPING_NAMES"],
}


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@lru_cache(maxsize=4)
def _package_info(library: str) -> tuple[str, Path] | None:
    if library not in _PACKAGES:
        return None
    try:
        distribution = metadata.distribution(library)
        root = Path(distribution.locate_file(library)).resolve()
        return (distribution.version, root) if root.is_dir() else None
    except metadata.PackageNotFoundError:
        return None


def _package_url(library: str, version: str, relative: str) -> str:
    return f"https://github.com/huggingface/{library}/blob/v{version}/src/{library}/{relative}"


@lru_cache(maxsize=4096)
def package_loader(module: str) -> dict | None:
    """Stable shared callable accepted directly by source_trace.trace_entry."""
    if not isinstance(module, str) or not _MODULE.fullmatch(module):
        return None
    library = module.split(".", 1)[0]
    info = _package_info(library)
    if not info:
        return None
    version, root = info
    parts = module.split(".")[1:]
    stem = root.joinpath(*parts) if parts else root
    paths = [stem.with_suffix(".py"), stem / "__init__.py"] if parts else [root / "__init__.py"]
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            continue
        try:
            if resolved.stat().st_size > _MAX_PACKAGE_BYTES:
                return None
            text = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None
        return {"module": module, "text": text, "path": str(resolved),
                "url": _package_url(library, version, resolved.relative_to(root).as_posix()),
                "revision": version, "library": library, "version": version,
                "library_version": version, "sha": None, "source_sha256": _hash(text),
                "source_kind": "installed_package"}
    return None


@lru_cache(maxsize=4)
def _class_index(library: str) -> dict[str, tuple[str, ...]]:
    info = _package_info(library)
    if not info:
        return {}
    _, root = info
    found = defaultdict(list)
    for path in sorted(root.rglob("*.py")):
        if path.name.startswith(("modular_", "convert_", "dummy_", "test_")):
            continue
        if any(part in {"tests", "__pycache__"} for part in path.relative_to(root).parts):
            continue
        try:
            if path.stat().st_size > _MAX_PACKAGE_BYTES:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        relative = path.relative_to(root).with_suffix("").parts
        if relative[-1] == "__init__":
            relative = relative[:-1]
        module = ".".join((library, *relative))
        for name in _CLASS.findall(text):
            found[name].append(module)
    return {name: tuple(sorted(set(modules))) for name, modules in found.items()}


@lru_cache(maxsize=1)
def _auto_mappings() -> dict[str, dict]:
    source = package_loader("transformers.models.auto.modeling_auto")
    if not source:
        return {}
    try:
        tree = ast.parse(source["text"])
    except SyntaxError:
        return {}
    result = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = [target.id for target in node.targets if isinstance(target, ast.Name) and target.id.endswith("MAPPING_NAMES")]
        if not names:
            continue
        value = node.value
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "OrderedDict" and len(value.args) == 1:
            value = value.args[0]
        try:
            mapping = dict(ast.literal_eval(value))
        except (ValueError, TypeError, SyntaxError):
            continue
        for name in names:
            result[name] = mapping
    return result


def clear_source_caches() -> None:
    """Explicitly reset only when installed package contents have changed."""
    _auto_mappings.cache_clear()
    _class_index.cache_clear()
    package_loader.cache_clear()
    _package_info.cache_clear()


class _Resolver:
    def __init__(self, model: dict, settings: dict | None, load_repository_file: Callable | None):
        self.model = model
        self.settings = settings or {}
        self.callback = load_repository_file
        self.repo = model["model_id"]
        self.sha = model.get("snapshot_sha")
        self.namespace = "repo_" + _hash(self.repo + "@" + str(self.sha))[:16]
        self.hub = model.get("hub") or {}
        self.library = self.hub.get("library_name") or (self.hub.get("cardData") or {}).get("library_name")
        self.configs = {name: value for name, value in (model.get("configs") or {}).items() if isinstance(value, dict)}
        self.sources = model.get("sources") or {}
        self.siblings = {item.get("rfilename") for item in self.hub.get("siblings", []) if isinstance(item, dict)}
        self.files: dict[str, dict] = {}
        self.issues: list[dict] = []
        self.entries: list[dict] = []
        self.repo_requests = 0
        self.repo_bytes = 0
        self.missing_modules: set[str] = set()
        self.variant = model.get("variant") or "unknown"
        self.variant_reference = self.variant in {"quantized", "adapter_unmerged", "adapter_unknown"} or self.library in {"peft", "gguf", "ggml"}
        if any(config.get("quantization_config") for config in self.configs.values()):
            self.variant_reference = True

    def issue(self, kind: str, **fields):
        issue = {"type": kind, "model_id": self.repo, **fields}
        if issue not in self.issues:
            self.issues.append(issue)

    def load_module(self, module: str) -> dict | None:
        if module in self.files:
            return self.files[module]
        if module in self.missing_modules or not isinstance(module, str) or not _MODULE.fullmatch(module):
            return None
        library = module.split(".", 1)[0]
        if library in _PACKAGES:
            source = package_loader(module)
            if source:
                self.files[module] = source
            return source
        relative = module[len(self.namespace) + 1:] if module.startswith(self.namespace + ".") else module
        if relative == self.namespace:
            relative = ""
        if relative.split(".", 1)[0] in {"torch", "numpy", "scipy", "PIL", "typing", "builtins", "os", "sys", "requests"}:
            return None
        base = relative.replace(".", "/")
        candidates = [base + ".py", base + "/__init__.py"] if base else ["__init__.py"]
        for filename in candidates:
            item = self.sources.get(filename)
            if not (isinstance(item, dict) and isinstance(item.get("text"), str)):
                if filename not in self.siblings or not self.callback:
                    continue
                if not self.sha:
                    self.issue("repository_revision_missing", file=filename)
                    continue
                if self.repo_requests >= int(self.settings.get("source_max_repo_files", 64)):
                    self.issue("repository_source_file_limit", limit=self.settings.get("source_max_repo_files", 64))
                    break
                self.repo_requests += 1
                try:
                    item = self.callback(self.model, filename)
                except Exception as error:
                    self.issue("repository_source_read_failed", file=filename, error_type=type(error).__name__)
                    item = None
                if not (isinstance(item, dict) and isinstance(item.get("text"), str)):
                    continue
            if item.get("sha") and self.sha and item["sha"] != self.sha:
                self.issue("repository_source_revision_mismatch", file=filename, expected_sha=self.sha, source_sha=item.get("sha"))
                continue
            text = item["text"]
            size = len(text.encode())
            if size > int(self.settings.get("source_max_file_bytes", 2_000_000)):
                self.issue("repository_source_size_limit", file=filename, bytes=size)
                continue
            if self.repo_bytes + size > int(self.settings.get("source_max_repo_bytes", 12_000_000)):
                self.issue("repository_source_total_size_limit", file=filename)
                break
            self.repo_bytes += size
            canonical = self.namespace + ("." + relative if relative else "")
            source = {"module": canonical, "text": text, "path": filename,
                      "url": item.get("url") or f"https://huggingface.co/{self.repo}/blob/{self.sha}/{filename}",
                      "revision": item.get("sha") or self.sha, "sha": item.get("sha") or self.sha,
                      "library": "repository", "version": None, "library_version": None,
                      "source_sha256": _hash(text), "source_kind": "repository_snapshot"}
            self.files[module] = source
            self.files[canonical] = source
            return source
        self.missing_modules.add(module)
        self.issue("repository_module_not_available", module=module, declared_paths=[p for p in candidates if p in self.siblings])
        return None

    def declaration_url(self, config_file: str, metadata_field: str | None = None) -> str:
        if metadata_field:
            return f"https://huggingface.co/api/models/{self.repo}"
        evidence = (self.model.get("config_evidence") or {}).get(config_file) or {}
        return evidence.get("url") or f"https://huggingface.co/{self.repo}/blob/{self.sha or 'main'}/{config_file}"

    def add_entry(self, module, class_name, *, config_file, component="model", scope="declared_library",
                  declaration_source="config.architectures", enabled_components=None,
                  component_status=None, mapping_evidence=None):
        source = self.load_module(module)
        if not source:
            self.issue("entry_source_unavailable", module=module, class_name=class_name, component=component)
            return
        library = source.get("library")
        if scope == "declared_library" and library == "repository":
            scope = "declared_repository"
        limitations = ["Static source inspection only; no model weights or repository Python are executed."]
        if library in _PACKAGES:
            limitations.append("Uses the installed package version; the original training runtime and target chip implementation are not verified.")
        if self.variant_reference:
            scope = "reference_component" if component != "model" and component != "pipeline" else "reference_declared_architecture"
            limitations.append("Quantization/adapter injection is unresolved; this is underlying declared architecture source, not proof of the deployed variant's operators.")
        elif self.library and self.library not in _PACKAGES and self.library != "repository" and library in _PACKAGES:
            scope = "reference_component" if component not in {"model", "pipeline"} else "reference_runtime_mismatch"
            limitations.append(f"Repository declares library {self.library}; the resolved {library} source is a reference implementation.")
        if component_status == "unknown":
            limitations.append("The pipeline class is declared but configured components are unknown; no default components were added.")
        methods = ["__call__"] if component == "pipeline" or "Tokenizer" in class_name or "Processor" in class_name else ["step", "scale_model_input"] if "Scheduler" in class_name else ["forward"]
        metadata_field = declaration_source if declaration_source.startswith("hub.") else None
        declaration_file = "model_index.json" if declaration_source.startswith("model_index.") else config_file
        entry = {"entry_module": source["module"], "class_name": class_name, "method_names": methods,
                 "scope": scope, "component": component, "config_file": config_file,
                 "source_kind": source["source_kind"], "library": library,
                 "library_version": source.get("version"), "source_revision": source.get("revision"),
                 "source_sha256": source["source_sha256"], "evidence_url": source["url"],
                 "declaration_source": declaration_source,
                 "declaration_evidence_url": self.declaration_url(declaration_file, metadata_field),
                 "observed_at": self.model.get("observed_at"),
                 "confidence": "medium" if metadata_field or "reference" in scope else "high",
                 "reference_limitations": limitations, "enabled_components": enabled_components,
                 "component_configuration_status": component_status}
        if mapping_evidence:
            entry["mapping_evidence"] = mapping_evidence
        identity = (entry["entry_module"], class_name, tuple(methods), component)
        if not any((e["entry_module"], e["class_name"], tuple(e["method_names"]), e["component"]) == identity for e in self.entries):
            self.entries.append(entry)

    def package_class(self, library, class_name, *, model_type=None, namespace=None):
        if not isinstance(class_name, str) or not re.fullmatch(r"[A-Za-z_]\w*", class_name):
            return None
        candidates = list(_class_index(library).get(class_name, ()))
        if namespace:
            candidates = [module for module in candidates if module.startswith(namespace + ".")]
        if len(candidates) > 1 and isinstance(model_type, str):
            specific = [module for module in candidates if f".models.{model_type.replace('-', '_')}." in module]
            if len(specific) == 1:
                candidates = specific
        if len(candidates) == 1:
            return candidates[0]
        self.issue("ambiguous_declared_class" if candidates else "declared_class_unavailable",
                   class_name=class_name, library=library, library_version=(_package_info(library) or (None,))[0],
                   candidates=candidates)
        return None

    def repo_class(self, class_name):
        matches = []
        for filename, item in self.sources.items():
            if not filename.endswith(".py") or not isinstance(item, dict) or not isinstance(item.get("text"), str):
                continue
            if class_name in _CLASS.findall(item["text"]):
                path = filename[:-3].replace("/", ".")
                if path.endswith(".__init__"):
                    path = path[:-9]
                if _MODULE.fullmatch(path):
                    matches.append(self.namespace + "." + path)
        if len(matches) == 1:
            return matches[0]
        if matches:
            self.issue("ambiguous_repository_class", class_name=class_name, candidates=matches)
        return None

    def resolve_class(self, class_name, library, config, **entry_fields):
        if not isinstance(class_name, str):
            return
        namespace = None
        if library not in _PACKAGES:
            info = _package_info("diffusers")
            if info and isinstance(library, str) and re.fullmatch(r"[A-Za-z_]\w*", library) and (info[1] / "pipelines" / library).is_dir():
                namespace, library = "diffusers.pipelines." + library, "diffusers"
            else:
                module = self.repo_class(class_name)
                if module:
                    self.add_entry(module, class_name, **entry_fields)
                else:
                    self.issue("unsupported_component_library", library=library, class_name=class_name)
                return
        module = self.package_class(library, class_name, model_type=config.get("model_type"), namespace=namespace)
        if not module:
            module = self.repo_class(class_name)
        if module:
            self.add_entry(module, class_name, **entry_fields)

    def root_config(self):
        disk = dict(self.configs.get("config.json") or {})
        hub_config = self.hub.get("config") or {}
        hub_config = hub_config if isinstance(hub_config, dict) else {}
        field_sources = {}
        for key in ("architectures", "auto_map", "model_type", "quantization_config"):
            current, candidate = disk.get(key), hub_config.get(key)
            if current not in (None, "", [], {}):
                field_sources[key] = "config." + key
                if candidate not in (None, "", [], {}) and candidate != current:
                    self.issue("configuration_metadata_conflict", field=key, preferred="pinned_config")
            elif candidate not in (None, "", [], {}):
                disk[key] = candidate
                field_sources[key] = "hub.config." + key
        return disk, field_sources

    def resolve_auto_map(self, config, field_sources):
        mapping = config.get("auto_map")
        if not isinstance(mapping, dict):
            return False
        declarations = []
        for key, value in mapping.items():
            if not key.startswith("AutoModel"):
                continue
            for reference in value if isinstance(value, (list, tuple)) else [value]:
                if not isinstance(reference, str):
                    continue
                owner, separator, target = reference.partition("--")
                if separator:
                    if owner.casefold() != self.repo.casefold():
                        self.issue("cross_repository_auto_map_unresolved", auto_class=key, reference=reference)
                        continue
                else:
                    target = owner
                module, dot, class_name = target.rpartition(".")
                if dot and _MODULE.fullmatch(module) and re.fullmatch(r"[A-Za-z_]\w*", class_name):
                    declarations.append((key, self.namespace + "." + module, class_name))
                else:
                    self.issue("invalid_auto_map_reference", auto_class=key, reference=reference)
        architectures = config.get("architectures") or []
        selected = [item for item in declarations if item[2] in architectures]
        if not selected:
            selected = declarations
        ambiguous = len({(module, name) for _, module, name in selected}) > 1
        for key, module, class_name in selected:
            self.add_entry(module, class_name, config_file="config.json",
                           scope="reference_auto_map_alternative" if ambiguous else "declared_repository",
                           declaration_source=field_sources.get("auto_map", "config.auto_map") + "." + key)
        return any(str(key).startswith("AutoModel") for key in mapping)

    def run(self):
        config, fields = self.root_config()
        if config.get("quantization_config"):
            self.variant_reference = True
        if self.variant_reference:
            self.issue("execution_variant_not_resolved", variant=self.variant, declared_library=self.library,
                       reason="Quantization or adapter injection requires its own implementation evidence; resolved backbone entries are references only")
        auto_declared = self.resolve_auto_map(config, fields)
        if not auto_declared:
            architectures = config.get("architectures") or []
            if isinstance(architectures, str):
                architectures = [architectures]
            for class_name in architectures:
                self.resolve_class(class_name, "transformers", config, config_file="config.json",
                                   declaration_source=fields.get("architectures", "config.architectures"))
            # Only an exact, locally registered task mapping is allowed here;
            # it is explicitly a reference, never an invented generic model.
            if not architectures and config.get("model_type") and self.library == "transformers":
                task = self.hub.get("pipeline_tag") or (self.model.get("legacy") or {}).get("sub_task_type")
                candidates = []
                for mapping_name in _AUTO_TASKS.get(task, []):
                    value = _auto_mappings().get(mapping_name, {}).get(config["model_type"])
                    for name in value if isinstance(value, (list, tuple)) else [value]:
                        if isinstance(name, str):
                            candidates.append((name, mapping_name))
                if len({name for name, _ in candidates}) == 1:
                    name, mapping_name = candidates[0]
                    mapping_source = package_loader("transformers.models.auto.modeling_auto")
                    self.resolve_class(name, "transformers", config, config_file="config.json",
                                       scope="reference_auto_mapping", declaration_source=fields.get("model_type", "config.model_type"),
                                       mapping_evidence={"mapping": mapping_name, "model_type": config["model_type"],
                                                         "url": mapping_source["url"], "version": mapping_source["version"]})
                elif candidates:
                    self.issue("ambiguous_auto_mapping", model_type=config["model_type"], task=task, candidates=candidates)

        index = self.configs.get("model_index.json") or {}
        pipeline = index.get("_class_name")
        pipeline_source = "model_index._class_name"
        hub_diffusers = (self.hub.get("config") or {}).get("diffusers") or {}
        if isinstance(hub_diffusers, dict):
            if pipeline and hub_diffusers.get("_class_name") and pipeline != hub_diffusers["_class_name"]:
                self.issue("configuration_metadata_conflict", field="diffusers._class_name", preferred="pinned_model_index")
            elif not pipeline and hub_diffusers.get("_class_name"):
                pipeline = hub_diffusers["_class_name"]
                pipeline_source = "hub.config.diffusers._class_name"
        components = {key: value for key, value in index.items()
                      if not key.startswith("_") and isinstance(value, (list, tuple)) and len(value) == 2
                      and value[0] is not None and value[1] is not None}
        enabled = sorted(components) if index else None
        if pipeline:
            self.resolve_class(pipeline, "diffusers", index, config_file="model_index.json", component="pipeline",
                               declaration_source=pipeline_source, enabled_components=enabled,
                               component_status="declared" if index else "unknown")
        for component, (library, class_name) in sorted(components.items()):
            component_file = component + "/config.json"
            component_config = self.configs.get(component_file) or {}
            self.resolve_class(class_name, library, component_config, config_file=component_file, component=component,
                               scope="declared_component", declaration_source="model_index." + component,
                               enabled_components=enabled, component_status="declared")
        # Standalone Diffusers component repositories declare _class_name in
        # config.json without a pipeline or Transformers architectures.
        if not pipeline and not auto_declared and not config.get("architectures") and config.get("_class_name"):
            self.resolve_class(config["_class_name"], "diffusers", config, config_file="config.json",
                               declaration_source="config._class_name")
        if not self.entries:
            self.issue("no_resolved_implementation_entry", reason="No exact available declared class or source entry; no generic architecture was substituted")
        return {"model_id": self.repo, "entries": self.entries, "source_files": self.files,
                "issues": self.issues, "load_module": self.load_module, "package_loader": package_loader,
                "repository_namespace": self.namespace}


def resolve_sources(model: dict, settings: dict | None = None, *, load_repository_file=None) -> dict:
    """Resolve implementation entries and return read-only, lazy source loaders.

    ``load_repository_file(model, filename)`` may return ``{text,url,sha}``.
    It is called only for an exact snapshot-listed Python file needed by a
    declared auto-map entry or a module requested by static dependency traversal.
    The two loader callables are runtime objects; entries/issues/source_files
    are plain serializable records suitable for explicit artifact projection.
    """
    return _Resolver(model, settings, load_repository_file).run()
