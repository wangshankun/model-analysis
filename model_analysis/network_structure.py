"""Read-only construction bindings for network-definition forward analysis.

No model, repository module, constructor, tensor API or weight file is executed.
The returned runtime objects describe only statically selected declarations.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.metadata
from pathlib import Path
import warnings

from .definition_counts import _Instance, _Repeat, _UNKNOWN
from .expanded_structures import ExpandedDefinitions, prepare_config
from .source_resolver import package_loader, resolve_sources


@dataclass(frozen=True)
class SymbolReference:
    name: str


@dataclass
class BoundMethod:
    instance: _Instance
    method: str


@dataclass
class PartialCall:
    function: object
    args: list
    kwargs: dict


class ModuleListValue(list):
    container_kind = "module_list"


class SequentialValue(list):
    container_kind = "sequential"


class ModuleDictValue(dict):
    container_kind = "module_dict"


def sequence_length(value):
    return sum(item.count if isinstance(item, _Repeat) else 1 for item in value)


_TEXT_LITERAL_FIELDS = frozenset({"num_hidden_layers", "hidden_size", "intermediate_size",
                                "num_attention_heads", "hidden_act", "attention_bias",
                                "attention_dropout", "mlp_bias"})


@lru_cache(maxsize=4)
def _literal_text_config_rule(outer_type, text_type):
    """Verify installed config selection and literal declarations without imports."""
    outer_class = {"llava": "LlavaConfig", "llava_next": "LlavaNextConfig"}.get(outer_type)
    text_class = {"llama": "LlamaConfig", "mistral": "MistralConfig"}.get(text_type)
    if not outer_class or not text_class:
        return None
    outer = package_loader(f"transformers.models.{outer_type}.configuration_{outer_type}")
    source = package_loader(f"transformers.models.{text_type}.configuration_{text_type}")
    auto_config = package_loader("transformers.models.auto.configuration_auto")
    mapping = package_loader("transformers.models.auto.auto_mappings")
    if not all((outer, source, mapping, auto_config)):
        return None
    if not any(isinstance(n, ast.ImportFrom) and n.module == "auto_mappings" and n.level == 1
               and any(a.name == "CONFIG_MAPPING_NAMES" and not a.asname for a in n.names)
               for n in ast.parse(auto_config["text"]).body):
        return None
    outer_node = next((n for n in ast.parse(outer["text"]).body if isinstance(n, ast.ClassDef) and n.name == outer_class), None)
    text_node = next((n for n in ast.parse(source["text"]).body if isinstance(n, ast.ClassDef) and n.name == text_class), None)
    if not outer_node or not text_node:
        return None
    # The actual outer configuration must pass this explicit nested model_type
    # to CONFIG_MAPPING. We never infer it from a repository/model name.
    expected = ast.parse("self.text_config = CONFIG_MAPPING[self.text_config['model_type']](**self.text_config)").body[0]
    selector = next((n for n in ast.walk(outer_node) if isinstance(n, ast.Assign) and ast.dump(n) == ast.dump(expected)), None)
    mapping_node = next((n for n in ast.parse(mapping["text"]).body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "CONFIG_MAPPING_NAMES" for t in n.targets)), None)
    pair = next((n for n in ast.walk(mapping_node) if isinstance(n, ast.Tuple)
                 and len(n.elts) == 2 and all(isinstance(x, ast.Constant) for x in n.elts)
                 and tuple(x.value for x in n.elts) == (text_type, text_class)), None) if mapping_node else None
    model_type = next((n.value.value for n in text_node.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "model_type" for t in n.targets)
                       and isinstance(n.value, ast.Constant)), None)
    if not selector or not pair or model_type != text_type or not any(isinstance(n, ast.Name) and n.id == "strict" for n in text_node.decorator_list):
        return None
    defaults = {}
    assigned = {n.attr for fn in text_node.body if isinstance(fn, ast.FunctionDef)
                for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                and isinstance(n.value, ast.Name) and n.value.id == "self"}
    lines = source["text"].splitlines()
    for node in text_node.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        field = node.target.id
        if field not in _TEXT_LITERAL_FIELDS or field in assigned:
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        if type(value) not in (int, float, str, bool):
            continue
        defaults[field] = (value, node.lineno, lines[node.lineno - 1].strip())
    return {"defaults": defaults, "source": source, "outer": outer, "selector_line": selector.lineno,
            "mapping": mapping, "mapping_line": pair.lineno, "class_name": text_class}


def prepare_literal_text_config(config, module, class_name):
    """Opt-in installed-version defaults for declared LLaVA Llama/Mistral text."""
    result = deepcopy(config)
    outer_type = result.get("model_type")
    outer_classes = {"llava": {"LlavaModel", "LlavaForConditionalGeneration"},
                     "llava_next": {"LlavaNextModel", "LlavaNextForConditionalGeneration"}}
    text_config = result.get("text_config")
    if (outer_type not in outer_classes or class_name not in outer_classes[outer_type]
            or module != f"transformers.models.{outer_type}.modeling_{outer_type}"
            or not isinstance(text_config, dict) or text_config.get("model_type") not in {"llama", "mistral"}):
        return result, [], []
    rule = _literal_text_config_rule(outer_type, text_config["model_type"])
    if not rule:
        return result, [], ["installed_literal_text_config_source_rule_not_verified"]
    source, evidence = rule["source"], []
    for field, (value, line, code) in sorted(rule["defaults"].items()):
        if field in text_config:
            continue
        text_config[field] = value
        evidence.append({"reason": "installed_literal_text_config_default", "field": "text_config." + field,
                         "value": value, "module": source["module"], "class_name": rule["class_name"],
                         "path": source.get("path"), "url": source.get("url"), "line": line, "source_line": code,
                         "source_sha256": source.get("source_sha256") or source.get("sha"),
                         "library_version": source.get("version") or source.get("revision"),
                         "selector_module": rule["outer"]["module"], "selector_line": rule["selector_line"],
                         "mapping_module": rule["mapping"]["module"], "mapping_line": rule["mapping_line"],
                         "interpretation": "installed_library_version_only; not historical_checkpoint_defaults"})
    return result, evidence, []


@lru_cache(maxsize=1)
def _qwen2_5_flat_config_rule():
    """Recognize the installed, explicit legacy-config adaptation exactly."""
    source = package_loader("transformers.models.qwen2_5_vl.configuration_qwen2_5_vl")
    if not source:
        return None
    classes = {node.name: node for node in ast.parse(source["text"]).body if isinstance(node, ast.ClassDef)}
    root = classes.get("Qwen2_5_VLConfig")
    text = classes.get("Qwen2_5_VLTextConfig")
    vision = classes.get("Qwen2_5_VLVisionConfig")
    if not all((root, text, vision)):
        return None
    root_fn = next((n for n in root.body if isinstance(n, ast.FunctionDef) and n.name == "__post_init__"), None)
    text_fn = next((n for n in text.body if isinstance(n, ast.FunctionDef) and n.name == "__post_init__"), None)
    expected_root = '''
def __post_init__(self, **kwargs):
    if isinstance(self.vision_config, dict):
        self.vision_config = self.sub_configs["vision_config"](**self.vision_config)
    elif self.vision_config is None:
        self.vision_config = self.sub_configs["vision_config"]()
    text_params = inspect.signature(self.sub_configs["text_config"].__init__).parameters.keys()
    text_params = list(text_params) + ["rope_parameters", "rope_scaling", "rope_theta"]
    text_kwargs = {key: kwargs.pop(key) for key in text_params if key in kwargs}
    if isinstance(self.text_config, dict):
        self.text_config = self.sub_configs["text_config"](**self.text_config)
    elif self.text_config is None:
        text_kwargs["dtype"] = kwargs.get("torch_dtype", kwargs.get("dtype"))
        self.text_config = self.sub_configs["text_config"](**text_kwargs)
    super().__post_init__(**kwargs)
'''
    expected_text = '''
def __post_init__(self, **kwargs):
    self.sliding_window = self.sliding_window if self.use_sliding_window else None
    if self.num_key_value_heads is None:
        self.num_key_value_heads = self.num_attention_heads
    if self.layer_types is None:
        self.layer_types = ["sliding_attention" if self.sliding_window is not None and i >= self.max_window_layers else "full_attention" for i in range(self.num_hidden_layers)]
    super().__post_init__(**kwargs)
'''
    if (not root_fn or not text_fn or ast.dump(root_fn) != ast.dump(ast.parse(expected_root).body[0])
            or ast.dump(text_fn) != ast.dump(ast.parse(expected_text).body[0])):
        return None
    sub_configs = next((n.value for n in root.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "sub_configs" for t in n.targets)), None)
    expected_sub = ast.parse("{'vision_config': Qwen2_5_VLVisionConfig, 'text_config': Qwen2_5_VLTextConfig}", mode="eval").body
    if sub_configs is None or ast.dump(sub_configs) != ast.dump(expected_sub):
        return None
    def declarations(cls):
        defaults, model_type = {}, None
        for node in cls.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                try: defaults[node.target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError): pass
            elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "model_type" for t in node.targets):
                try: model_type = ast.literal_eval(node.value)
                except (ValueError, TypeError): pass
        return defaults, model_type
    text_defaults, text_type = declarations(text)
    vision_defaults, vision_type = declarations(vision)
    _, root_type = declarations(root)
    if (root_type, text_type, vision_type) != ("qwen2_5_vl", "qwen2_5_vl_text", "qwen2_5_vl_vision"):
        return None
    return {"text_defaults": text_defaults, "vision_defaults": vision_defaults,
            "text_type": text_type, "vision_type": vision_type, "source": source,
            "root_line": root_fn.lineno, "text_line": text_fn.lineno}


def prepare_qwen2_5_flat_config(config, module, class_name):
    """Apply only source-verified Qwen2.5-VL flat-checkpoint compatibility."""
    result = deepcopy(config)
    if (module != "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl"
            or class_name not in {"Qwen2_5_VLForConditionalGeneration", "Qwen2_5_VLModel"}
            or result.get("model_type") != "qwen2_5_vl" or result.get("text_config") is not None):
        return result, [], []
    rule = _qwen2_5_flat_config_rule()
    if not rule:
        return result, [], ["qwen2_5_flat_config_source_rule_not_verified"]
    text_defaults = rule["text_defaults"]
    text = deepcopy(text_defaults)
    accepted = set(text_defaults) | {"rope_parameters", "rope_scaling", "rope_theta"}
    copied = sorted(key for key in accepted if key in result)
    text.update({key: deepcopy(result[key]) for key in copied})
    text["model_type"] = rule["text_type"]
    text["dtype"] = result.get("torch_dtype", result.get("dtype"))
    if text.get("use_sliding_window") not in (True, False, None):
        return result, [], ["qwen2_5_flat_config_sliding_flag_unresolved"]
    text["sliding_window"] = text.get("sliding_window") if text.get("use_sliding_window") else None
    if text.get("num_key_value_heads") is None:
        text["num_key_value_heads"] = text.get("num_attention_heads")
    if text.get("layer_types") is None:
        layers, boundary = text.get("num_hidden_layers"), text.get("max_window_layers")
        if not isinstance(layers, int) or isinstance(layers, bool) or not 0 <= layers <= 100_000:
            return result, [], ["qwen2_5_flat_config_layer_count_unresolved"]
        if text.get("sliding_window") is not None and (not isinstance(boundary, int) or isinstance(boundary, bool)):
            return result, [], ["qwen2_5_flat_config_window_boundary_unresolved"]
        text["layer_types"] = ["sliding_attention" if text.get("sliding_window") is not None and i >= boundary else "full_attention"
                               for i in range(layers)]
    result["text_config"] = text
    vision_input = result.get("vision_config")
    if vision_input is None or isinstance(vision_input, dict):
        vision = deepcopy(rule["vision_defaults"])
        vision.update(deepcopy(vision_input or {}))
        vision.setdefault("model_type", rule["vision_type"])
        result["vision_config"] = vision
    source = rule["source"]
    evidence = {"reason": "installed_qwen2_5_vl_flat_config_adaptation", "module": source["module"],
                "url": source.get("url"), "source_sha256": source.get("source_sha256") or source.get("sha"),
                "line": rule["root_line"], "layer_types_rule_line": rule["text_line"],
                "copied_text_fields": copied, "defaulted_text_fields": sorted(set(text_defaults)-set(copied)),
                "text_layers": text.get("num_hidden_layers"), "nested_configs_overwritten": False}
    return result, [evidence], []


@lru_cache(maxsize=128)
def torch_source_loader(module):
    """Pinned installed PyTorch Python text, without importing torch."""
    if not isinstance(module, str) or not module.startswith("torch.") or any(not part.isidentifier() for part in module.split(".")):
        return None
    try:
        dist = importlib.metadata.distribution("torch")
        root = Path(dist.locate_file("torch")).resolve()
        relative = module.split(".")[1:]
        for path in (root.joinpath(*relative).with_suffix(".py"), root.joinpath(*relative, "__init__.py")):
            path = path.resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 3_000_000:
                continue
            text = path.read_text(encoding="utf-8")
            sha = hashlib.sha256(text.encode()).hexdigest()
            version = dist.version
            return {"module": module, "text": text, "path": str(path), "library": "torch",
                    "version": version, "revision": version, "sha": sha, "source_sha256": sha,
                    "url": f"https://github.com/pytorch/pytorch/blob/v{version.split('+')[0]}/torch/{path.relative_to(root).as_posix()}"}
    except (importlib.metadata.PackageNotFoundError, OSError, UnicodeError):
        pass
    return None


@lru_cache(maxsize=128)
def _parse_source(module, text, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(text)
    classes, functions, aliases, constants = {}, {}, {}, {}
    package = module.split(".") if str(path or "").endswith("__init__.py") else module.split(".")[:-1]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = node
        elif isinstance(node, ast.Import):
            aliases.update({a.asname or a.name.split(".")[0]: a.name if a.asname else a.name.split(".")[0] for a in node.names})
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(package[:len(package)-node.level+1] + ([node.module] if node.module else [])) if node.level else node.module or ""
            aliases.update({a.asname or a.name: base + "." + a.name for a in node.names if a.name != "*"})
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value
    return tree, classes, functions, aliases, constants


class NetworkStructure(ExpandedDefinitions):
    """Constructor contexts plus exact class/method resolution for an evaluator."""

    def __init__(self, loader, limit=1200, max_statements=60000):
        super().__init__(loader, limit)
        self.instance_records = {}
        self._symbol_cache = {}
        self._mro_cache = {}
        self._constructor_stack = []
        self._active_functions = set()
        self.max_statements = max_statements
        self.statement_count = 0
        self.configuration_evidence = []

    def load(self, module):
        if module in self.modules:
            return self.modules[module]
        self.modules[module] = None
        if len(self.modules) > 256:
            self.gaps.add("source_module_budget_exhausted")
            return None
        try:
            raw = self.loader(module)
            if not raw:
                return None
            get = raw.get if isinstance(raw, dict) else lambda k, d=None: getattr(raw, k, d)
            text, path = get("text", ""), get("path")
            actual = get("module", module)
            tree, classes, functions, aliases, constants = _parse_source(actual, text, path)
            source = {"module": actual, "classes": classes, "functions": functions, "aliases": aliases,
                      "constants": constants, "tree": tree, "text": text, "path": path, "url": get("url"),
                      "sha256": hashlib.sha256(text.encode()).hexdigest(), "revision": get("revision"),
                      "lines": text.splitlines()}
            self.modules[module] = source
            self.modules[actual] = source
            return source
        except (OSError, SyntaxError, ValueError, TypeError, RecursionError):
            self.gaps.add("source_unavailable_or_unparseable:" + str(module))
            return None

    def resolve_symbol(self, symbol, seen=None):
        """Return (source, definition, canonical name), following explicit imports."""
        if symbol in self._symbol_cache:
            return self._symbol_cache[symbol]
        seen = set() if seen is None else seen
        if not isinstance(symbol, str) or symbol in seen:
            return None
        seen.add(symbol)
        # torch.nn reexports its modules with '*'; the modules package has
        # explicit imports, so no class-name catalogue or generic guess is used.
        candidates = [symbol]
        if symbol.startswith("torch.nn.") and len(symbol.split(".")) == 3:
            candidates.append("torch.nn.modules." + symbol.rsplit(".", 1)[-1])
        for candidate in candidates:
            parts = candidate.split(".")
            for cut in range(len(parts)-1, 0, -1):
                source = self.load(".".join(parts[:cut]))
                if source is None:
                    continue
                tail = parts[cut:]
                if len(tail) == 1:
                    node = source["classes"].get(tail[0]) or source["functions"].get(tail[0])
                    if node is not None:
                        result = source, node, source["module"] + "." + tail[0]
                        self._symbol_cache[symbol] = result
                        return result
                if tail[0] in source["aliases"]:
                    result = self.resolve_symbol(".".join([source["aliases"][tail[0]], *tail[1:]]), seen)
                    if result:
                        self._symbol_cache[symbol] = result
                        return result
        self._symbol_cache[symbol] = None
        return None

    def mro(self, symbol, active=None):
        if symbol in self._mro_cache:
            return self._mro_cache[symbol]
        active = set() if active is None else active
        if symbol in active:
            self.gaps.add("class_inheritance_cycle:" + symbol)
            return []
        resolved = self.resolve_symbol(symbol)
        if not resolved or not isinstance(resolved[1], ast.ClassDef):
            return [symbol]
        source, cls, canonical = resolved
        active = {*active, symbol}
        bases = []
        for node in cls.bases:
            base = self.symbol(node, source)
            if isinstance(node, ast.Name) and node.id == "object":
                continue
            if not base:
                self.gaps.add("dynamic_base_class:" + canonical)
                return []
            found = self.resolve_symbol(base)
            bases.append(found[2] if found else base)
        sequences = [list(self.mro(base, active)) for base in bases] + [list(bases)]
        result = [canonical]
        while any(sequences):
            sequences = [items for items in sequences if items]
            candidate = next((items[0] for items in sequences if all(items[0] not in other[1:] for other in sequences)), None)
            if candidate is None:
                self.gaps.add("inconsistent_or_unresolved_mro:" + canonical)
                return []
            result.append(candidate)
            for items in sequences:
                if items[0] == candidate:
                    items.pop(0)
        self._mro_cache[symbol] = result
        return result

    def _method_definition(self, instance, method, after=None):
        lineage = self.mro(instance.name)
        if after in lineage:
            lineage = lineage[lineage.index(after)+1:]
        for owner in lineage:
            resolved = self.resolve_symbol(owner)
            if not resolved:
                self.gaps.add("method_resolution_unavailable_base:" + owner + "." + method)
                return None
            if not isinstance(resolved[1], ast.ClassDef):
                continue
            source, cls, canonical = resolved
            for fn in cls.body:
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == method:
                    return source, fn, canonical
        return None

    def context(self, instance):
        if not isinstance(instance, _Instance):
            return None
        if id(instance) not in self.instance_records and id(instance) not in self.allocated:
            self.expand(instance, member_path="dynamic." + instance.name.rsplit(".", 1)[-1])
        return self.instance_records.get(id(instance))

    def resolve_method(self, instance, method):
        record = self.context(instance)
        resolved = self._method_definition(instance, method) if record else None
        if resolved:
            source, fn, _ = resolved
            return source, fn, record["env"]
        return None

    def _activation(self, node, env, source):
        symbol = self.symbol(node.value, source)
        if symbol != "transformers.activations.ACT2FN":
            return _UNKNOWN
        key = self.evaluate(node.slice, env, source)
        module = self.load("transformers.activations")
        if not module or not isinstance(key, str):
            return _UNKNOWN
        factory = module["constants"].get("ACT2FN")
        registry = module["constants"].get("ACT2CLS")
        cls = module["classes"].get("ClassInstantier")
        getter = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__getitem__"), None) if cls else None
        # Verify the installed mapping's explicit class-instantiation rule.
        expected = "cls, kwargs = content if isinstance(content, tuple) else (content, {})"
        if not (isinstance(factory, ast.Call) and isinstance(factory.func, ast.Name) and factory.func.id == "ClassInstantier"
                and len(factory.args) == 1 and isinstance(factory.args[0], ast.Name) and factory.args[0].id == "ACT2CLS"
                and isinstance(registry, ast.Dict) and getter and expected in ast.unparse(getter)
                and "return cls(**kwargs)" in ast.unparse(getter)):
            self.gaps.add("activation_registry_rule_unresolved")
            return _UNKNOWN
        for name, value in zip(registry.keys, registry.values):
            if isinstance(name, ast.Constant) and name.value == key:
                kwargs = {}
                if isinstance(value, ast.Tuple) and len(value.elts) == 2:
                    try:
                        kwargs = ast.literal_eval(value.elts[1])
                    except (ValueError, TypeError):
                        return _UNKNOWN
                    value = value.elts[0]
                target = self.symbol(value, module)
                if target and isinstance(kwargs, dict):
                    return _Instance(target, [], kwargs)
        self.gaps.add("activation_registry_key_unresolved:" + key)
        return _UNKNOWN

    def evaluate(self, node, env, source):
        if node is None:
            return _UNKNOWN
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in source["aliases"] or node.id in source["classes"] or node.id in source["functions"]:
                return SymbolReference(self.symbol(node, source))
            value = source["constants"].get(node.id)
            if value is not None:
                try:
                    return ast.literal_eval(value)
                except (ValueError, TypeError):
                    pass
        if isinstance(node, ast.Attribute):
            parent = self.evaluate(node.value, env, source)
            if isinstance(parent, SymbolReference):
                return SymbolReference(parent.name + "." + node.attr)
            if isinstance(parent, _Instance):
                record = self.context(parent)
                if record and node.attr in record["env"]["self"]:
                    return record["env"]["self"][node.attr]
                return BoundMethod(parent, node.attr)
            if isinstance(node.value, ast.Name) and node.value.id == "self" and isinstance(parent, dict) and node.attr not in parent and self._constructor_stack:
                instance = self._constructor_stack[-1]["instance"]
                if self._method_definition(instance, node.attr):
                    return BoundMethod(instance, node.attr)
        if isinstance(node, ast.Subscript):
            activation = self._activation(node, env, source)
            if activation is not _UNKNOWN:
                return activation
        if isinstance(node, ast.Call):
            name = self.symbol(node.func, source)
            if name and name.endswith(".AutoModel.from_config"):
                return super().evaluate(node, env, source)
            args = [self.evaluate(arg, env, source) for arg in node.args]
            kwargs = {}
            for keyword in node.keywords:
                value = self.evaluate(keyword.value, env, source)
                if keyword.arg:
                    kwargs[keyword.arg] = value
                elif isinstance(value, dict):
                    kwargs.update(value)
                else:
                    self.gaps.add("constructor_kwargs_unpack_unresolved")
            if isinstance(node.func, ast.Name):
                builtin = node.func.id
                if builtin == "len" and len(args) == 1 and isinstance(args[0], (ModuleListValue, SequentialValue)):
                    return sequence_length(args[0])
                if builtin in {"int", "float", "bool", "str"} and len(args) == 1 and isinstance(args[0], (int, float, bool, str)):
                    try:
                        return {"int": int, "float": float, "bool": bool, "str": str}[builtin](args[0])
                    except (ValueError, OverflowError):
                        return _UNKNOWN
                if builtin in {"enumerate", "zip", "reversed", "list", "tuple"} and args and all(isinstance(a, (list, tuple, range)) for a in args) and max(map(len, args)) <= 512:
                    operation = {"enumerate": enumerate, "zip": zip, "reversed": reversed, "list": list, "tuple": tuple}[builtin]
                    return list(operation(*args))
                if builtin in {"range", "len", "getattr", "hasattr"}:
                    return super().evaluate(node, env, source)
            value = self.evaluate(node.func, env, source)
            if isinstance(value, BoundMethod):
                resolved = self._method_definition(value.instance, value.method)
                context = self.context(value.instance)
                if resolved and context:
                    return self._function(resolved[0], resolved[1], args, kwargs, context["env"]["self"])
                return _UNKNOWN
            symbol = value.name if isinstance(value, SymbolReference) else name
            if not symbol:
                return super().evaluate(node, env, source)
            leaf = symbol.rsplit(".", 1)[-1]
            if symbol == "functools.partial" and args:
                return PartialCall(args[0], args[1:], kwargs)
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"lower", "upper"} and not args and not kwargs:
                receiver = self.evaluate(node.func.value, env, source)
                if isinstance(receiver, str):
                    return receiver.lower() if node.func.attr == "lower" else receiver.upper()
            if symbol.startswith("torch.nn.") and leaf in {"ModuleList", "Sequential", "ModuleDict"}:
                if leaf == "ModuleDict":
                    return ModuleDictValue(args[0]) if args and isinstance(args[0], dict) else _UNKNOWN
                items = args[0] if len(args) == 1 and isinstance(args[0], list) else args
                return (ModuleListValue if leaf == "ModuleList" else SequentialValue)(items)
            if symbol in {"torch.nn.Parameter", "torch.nn.parameter.Parameter"}:
                value = args[0] if args else _UNKNOWN
                return {**value, "parameter": True} if isinstance(value, dict) and value.get("kind") == "tensor" else {"kind": "tensor", "parameter": True, "shape": None}
            if symbol.startswith("torch.") and leaf in {"empty", "zeros", "ones", "full", "randn", "tensor", "as_tensor"}:
                if leaf in {"tensor", "as_tensor"}:
                    def data_shape(value):
                        if isinstance(value, (bool, int, float)):
                            return ()
                        if isinstance(value, (list, tuple)):
                            children = [data_shape(item) for item in value]
                            if not children:
                                return (0,)
                            if children[0] is not None and all(shape == children[0] for shape in children):
                                return (len(value), *children[0])
                        return None
                    return {"kind": "tensor", "shape": data_shape(args[0]) if args else None}
                shape = args[0] if args and isinstance(args[0], (list, tuple)) else args
                return {"kind": "tensor", "shape": tuple(shape) if shape and all(isinstance(x, int) and not isinstance(x, bool) for x in shape) else None}
            resolved = self.resolve_symbol(symbol.removesuffix("._from_config"))
            if resolved and isinstance(resolved[1], ast.ClassDef):
                return _Instance(resolved[2], args, kwargs)
            if resolved and isinstance(resolved[1], (ast.FunctionDef, ast.AsyncFunctionDef)):
                return self._function(resolved[0], resolved[1], args, kwargs)
            if symbol.startswith("torch.nn.") and leaf[:1].isupper():
                return _Instance(symbol, args, kwargs)
            self.gaps.add("constructor_call_unresolved:" + symbol)
            return _UNKNOWN
        return super().evaluate(node, env, source)

    def bind(self, target, value, env):
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)) and len(target.elts) == len(value):
            for child, item in zip(target.elts, value):
                self.bind(child, item, env)
            return
        if isinstance(target, ast.Subscript):
            source = self._constructor_stack[-1].get("source") if self._constructor_stack else None
            if source:
                parent, key = self.evaluate(target.value, env, source), self.evaluate(target.slice, env, source)
                if isinstance(parent, dict) and isinstance(key, (str, int)):
                    parent[key] = value
            return
        super().bind(target, value, env)

    def _bind_arguments(self, fn, args, kwargs, source, members=None):
        params = [*fn.args.posonlyargs, *fn.args.args]
        env = {}
        if params and params[0].arg in {"self", "cls"} and members is not None:
            env[params.pop(0).arg] = members
        defaults = dict(zip([p.arg for p in params][-len(fn.args.defaults):], fn.args.defaults)) if fn.args.defaults else {}
        for index, param in enumerate(params):
            env[param.arg] = kwargs.get(param.arg, args[index] if index < len(args) else self.evaluate(defaults.get(param.arg), env, source))
        for param, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            env[param.arg] = kwargs.get(param.arg, self.evaluate(default, env, source))
        if fn.args.kwarg:
            known = {p.arg for p in params + list(fn.args.kwonlyargs)}
            env[fn.args.kwarg.arg] = {k: v for k, v in kwargs.items() if k not in known}
        return env

    def _function(self, source, fn, args, kwargs, members=None):
        key = source["module"] + "." + fn.name
        if key in self._active_functions or len(self._active_functions) > 32:
            self.gaps.add("constructor_helper_recursion:" + key)
            return _UNKNOWN
        self._active_functions.add(key)
        try:
            _, value = self._statements(fn.body, self._bind_arguments(fn, args, kwargs, source, members), source)
            return value
        finally:
            self._active_functions.remove(key)

    def statements(self, statements, env, source):
        self._statements(statements, env, source)

    def _statements(self, statements, env, source):
        for node in statements:
            self.statement_count += 1
            if self.statement_count > self.max_statements:
                self.gaps.add("constructor_statement_budget_exhausted")
                return False, _UNKNOWN
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = self.evaluate(node.value, env, source)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self.bind(target, value, env)
                    if value is _UNKNOWN and isinstance(target, ast.Attribute):
                        self.gaps.add(f"unresolved_member:{source['module']}:{node.lineno}:{target.attr}")
            elif isinstance(node, ast.If):
                value = self.evaluate(node.test, env, source)
                if isinstance(value, (bool, int, str, type(None))):
                    returned, result = self._statements(node.body if value else node.orelse, env, source)
                    if returned:
                        return True, result
                else:
                    self.gaps.add(f"unresolved_constructor_branch:{source['module']}:{node.lineno}")
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                values = self.evaluate(node.iter, env, source)
                if not isinstance(values, (list, tuple, range)) or len(values) > 512 or any(isinstance(value, _Repeat) for value in values):
                    self.gaps.add(f"constructor_loop_unresolved:{source['module']}:{node.lineno}")
                    continue
                for value in values:
                    self.bind(node.target, value, env)
                    returned, result = self._statements(node.body, env, source)
                    if returned:
                        return True, result
                self._statements(node.orelse, env, source)
            elif isinstance(node, ast.Return):
                return True, self.evaluate(node.value, env, source)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Attribute) and call.func.attr == "__init__":
                    self._super_constructor(call, env, source)
                elif isinstance(call.func, ast.Attribute) and call.func.attr in {"register_modules", "register_buffer", "register_parameter"} and "self" in env:
                    if call.func.attr == "register_modules":
                        for kw in call.keywords:
                            if kw.arg:
                                env["self"][kw.arg] = self.evaluate(kw.value, env, source)
                    elif len(call.args) >= 2 and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                        env["self"][call.args[0].value] = self.evaluate(call.args[1], env, source)
                elif isinstance(call.func, ast.Attribute) and call.func.attr in {"append", "extend"}:
                    target = self.evaluate(call.func.value, env, source)
                    value = self.evaluate(call.args[0], env, source) if call.args else _UNKNOWN
                    if isinstance(target, list):
                        if call.func.attr == "append": target.append(value)
                        elif isinstance(value, list): target.extend(value)
                elif (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                      and call.func.value.id == "self" and call.func.attr.startswith("set_")
                      and self._constructor_stack):
                    # A source-defined setter may install a concrete attention
                    # processor; its assignments are bindings, not execution.
                    self.evaluate(call, env, source)
                # Weight initialization, post_init and runtime registration
                # are deliberately not interpreted as tensor execution.
            elif isinstance(node, (ast.While, ast.Try, ast.Match)):
                self.gaps.add(f"unsupported_constructor_control_flow:{source['module']}:{node.lineno}")
        return False, _UNKNOWN

    def _super_constructor(self, call, env, source):
        if not self._constructor_stack:
            return
        frame = self._constructor_stack[-1]
        target = call.func.value
        is_super = isinstance(target, ast.Call) and isinstance(target.func, ast.Name) and target.func.id == "super"
        resolved = self._method_definition(frame["instance"], "__init__", after=frame["owner"]) if is_super else None
        if not resolved:
            explicit = self.symbol(target, source)
            if explicit in {"torch.nn.Module", "torch.nn.modules.module.Module", "builtins.object"}:
                return
            if not is_super:
                found = self.resolve_symbol(explicit)
                if found and isinstance(found[1], ast.ClassDef):
                    fake = _Instance(found[2], [], {})
                    resolved = self._method_definition(fake, "__init__")
        if resolved:
            args = [self.evaluate(arg, env, source) for arg in call.args]
            if not is_super and args and args[0] is env.get("self"):
                args.pop(0)
            kwargs = {kw.arg: self.evaluate(kw.value, env, source) for kw in call.keywords if kw.arg}
            self._run_constructor(frame["instance"], resolved, args, kwargs, env["self"])

    def _run_constructor(self, instance, resolved, args, kwargs, members):
        source, fn, owner = resolved
        if owner == "torch.nn.modules.module.Module":
            return {"self": members}
        if any(frame["instance"] is instance and frame["owner"] == owner for frame in self._constructor_stack):
            self.gaps.add("constructor_super_recursion:" + owner)
            return {"self": members}
        env = self._bind_arguments(fn, args, kwargs, source, members)
        self._constructor_stack.append({"instance": instance, "owner": owner, "source": source})
        try:
            self._statements(fn.body, env, source)
        finally:
            self._constructor_stack.pop()
        return env

    def expand(self, instance, multiplier=1, member_path="", parent_evidence=None):
        if not isinstance(instance, _Instance):
            return super().expand(instance, multiplier, member_path, parent_evidence)
        if id(instance) in self.allocated:
            return
        if self.visits >= self.limit or instance.name in self.active or not 0 < multiplier <= 100_000:
            self.gaps.add("constructor_recursion_or_budget:" + str(instance.name))
            return
        resolved = self.resolve_symbol(instance.name)
        if not resolved or not isinstance(resolved[1], ast.ClassDef):
            self.gaps.add("constructor_unresolved:" + str(instance.name))
            return
        source, cls, canonical = resolved
        instance.name = canonical
        self.allocated[id(instance)] = instance
        self.active.add(canonical)
        self.visits += 1
        members = {}
        record = {"name": canonical, "instance": instance, "multiplier": multiplier, "member_path": member_path,
                  "source": source, "env": {"self": members}}
        self.instance_records[id(instance)] = record
        self.custom_instances.append(record)
        try:
            # Literal class attributes and callable class bindings, including
            # inherited defaults, are initialized before constructor statements.
            for owner in reversed(self.mro(canonical)):
                found = self.resolve_symbol(owner)
                if not found or not isinstance(found[1], ast.ClassDef): continue
                for node in found[1].body:
                    if isinstance(node, (ast.Assign, ast.AnnAssign)):
                        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                            if isinstance(target, ast.Name):
                                members[target.id] = self.evaluate(node.value, {"self": members}, found[0])
            constructor = self._method_definition(instance, "__init__")
            if constructor:
                record["env"] = self._run_constructor(instance, constructor, instance.args, instance.kwargs, members)
            for name, value in list(members.items()):
                if isinstance(value, (_Instance, _Repeat, list, ModuleDictValue)):
                    self.expand(value, multiplier, member_path + "." + name, {"module": source["module"], "class_name": cls.name,
                                "path": source["path"], "url": source["url"], "source_sha256": source["sha256"],
                                "line": constructor[1].lineno if constructor else cls.lineno})
        finally:
            self.active.remove(canonical)


def resolve_network(model, dependencies=None, *, load_module=None, resolved=None, settings=None,
                    load_repository_file=None):
    """Resolve independent declared network entry points; references are excluded.

    ``dependencies`` is accepted for caller compatibility but never used as a
    fallback architecture. Pipeline orchestration and preprocessing are omitted.
    """
    resolved = resolved or resolve_sources(model, settings, load_repository_file=load_repository_file)
    base_loader = load_module or resolved["load_module"]
    def loader(module):
        return torch_source_loader(module) if module.startswith("torch.") else base_loader(module)
    structure = NetworkStructure(loader, limit=int((settings or {}).get("network_max_constructors", 1200)))
    roots, issues = [], list(resolved.get("issues", []))
    for entry in resolved.get("entries", []):
        scope = entry.get("scope") or "reference"
        role = entry.get("component") or "model"
        name = entry.get("class_name") or ""
        if "reference" in scope:
            issues.append({"reason": "reference_implementation_excluded", "component": role, "scope": scope})
            continue
        if role == "pipeline" or any(token in name for token in ("Tokenizer", "Processor", "Scheduler")):
            continue
        filename = entry.get("config_file") or "config.json"
        config = model.get("configs", {}).get(filename)
        if not isinstance(config, dict) or not config:
            issues.append({"reason": "declared_network_config_unavailable", "component": role, "config_file": filename})
            continue
        if model.get("variant") in {"quantized", "adapter_unmerged", "adapter_unknown"} or config.get("quantization_config"):
            issues.append({"reason": "deployment_injection_unresolved", "component": role})
            continue
        module = entry["entry_module"]
        config, changes, gaps = prepare_config(config) if module.startswith("transformers.") else (deepcopy(config), [], [])
        config, compatibility_evidence, compatibility_gaps = prepare_qwen2_5_flat_config(config, module, name)
        changes.extend(compatibility_evidence)
        gaps.extend(compatibility_gaps)
        if (settings or {}).get("network_resolve_literal_text_config", False):
            config, literal_evidence, literal_gaps = prepare_literal_text_config(config, module, name)
            changes.extend(literal_evidence)
            gaps.extend(literal_gaps)
        structure.configuration_evidence.extend(changes)
        structure.gaps.update(gaps)
        instance = _Instance(module + "." + name, [], {})
        constructor = structure._method_definition(instance, "__init__")
        params = [*constructor[1].args.posonlyargs, *constructor[1].args.args][1:] if constructor else []
        if params and params[0].arg == "config":
            instance.args = [config]
        elif module.startswith("diffusers."):
            instance.kwargs = config
        structure.expand(instance, member_path=role)
        record = structure.context(instance)
        if not record:
            issues.append({"reason": "network_constructor_unresolved", "component": role, "class_name": name})
            continue
        methods = [method for method in entry.get("method_names", ["forward"]) if structure.resolve_method(instance, method)]
        vae = "vae" in role.casefold() or "autoencoder" in name.casefold()
        separate = vae and all(structure.resolve_method(instance, method) for method in ("encode", "decode"))
        for method_names in (["encode"], ["decode"]) if separate else ([methods] if methods else []):
            path = role + "." + method_names[0] if separate else role
            roots.append({"instance": instance, "structure": structure, "component": role, "config_file": filename,
                          "module": record["source"]["module"], "class_name": instance.name.rsplit(".", 1)[-1],
                          "path": path, "entry_methods": method_names, "analysis_role": "component",
                          "separate_method_scope": bool(separate), "implementation_scope": scope,
                          "declaration_evidence_url": entry.get("declaration_evidence_url"),
                          "configuration_evidence": changes, "config": config})
        if not methods and not separate:
            issues.append({"reason": "declared_network_method_unresolved", "component": role, "class_name": name})
    issues.extend({"reason": reason} for reason in sorted(structure.gaps))
    return {"model_id": model["model_id"], "roots": roots, "issues": issues, "load_module": loader,
            "structure": structure, "weights_loaded": False, "code_executed": False}
