"""Interpret model forward definitions without importing/executing model code.

This interpreter has symbolic tensors, source-defined objects, and literal
configuration values. It follows actual calls and exact structural loops until
a common PyTorch API boundary. It does not export a graph, allocate tensors,
evaluate Python with eval/exec, or assume a result for data-dependent branches.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import warnings

from .definition_counts import _Instance, _Repeat, _UNKNOWN
from .network_operators import operator_for_api


@dataclass(frozen=True)
class TensorSpec:
    """Abstract tensor; presence=None means it may also be None."""
    shape: tuple | None = None
    dtype: str | None = None
    presence: bool | None = True


@dataclass(frozen=True)
class _DType:
    name: str | None = None


@dataclass(frozen=True)
class _Device:
    name: str | None = None


@dataclass(frozen=True)
class _Symbol:
    name: str


@dataclass
class _Module:
    instance: _Instance
    path: str
    overrides: dict = field(default_factory=dict)


@dataclass
class _Method:
    value: object
    name: str


@dataclass
class _Lambda:
    node: ast.Lambda
    context: object


@dataclass
class _Record:
    fields: dict


@dataclass
class _Sequential:
    items: list
    path: str
    identity: int | None = None


@dataclass
class _Partial:
    function: object
    args: list
    kwargs: dict


@dataclass
class _Context:
    source: dict
    function: str
    env: dict
    owner: _Module | None
    chain: tuple
    multiplier: int = 1


@dataclass
class _Result:
    value: object = _UNKNOWN
    returned: bool = False
    stopped: bool = False


_TENSOR_NAMES = {"x", "y", "input", "inputs", "hidden_states", "encoder_hidden_states", "pixel_values",
                 "input_ids", "inputs_embeds", "sample", "latents", "query", "key", "value", "q", "k", "v",
                 "attention_mask", "position_ids", "image_embeds", "video_embeds", "timesteps", "timestep"}
_DTYPE_NAMES = {"float16", "float32", "float64", "bfloat16", "float", "double", "half", "int8", "int16",
                "int32", "int64", "uint8", "long", "int", "short", "bool", "complex64", "complex128"}
_METADATA_TORCH = {"torch.finfo", "torch.iinfo", "torch.is_tensor", "torch.is_grad_enabled", "torch.is_autocast_enabled",
                   "torch.get_default_dtype", "torch.get_autocast_dtype", "torch.device"}
_RUNTIME_PREFIXES = ("torch.compiler.", "torch.cuda.", "torch.jit.", "torch._dynamo.", "torch.distributed.", "torch.backends.")
_BUILTINS = {"len", "range", "enumerate", "zip", "list", "tuple", "dict", "set", "reversed", "iter", "next",
             "int", "float", "bool", "str", "isinstance", "issubclass", "getattr", "setattr", "hasattr", "super",
             "min", "max", "sum", "abs", "all", "any", "callable", "slice", "print", "type", "round"}
_SHAPE_METHODS = {"view", "reshape", "flatten", "unflatten", "transpose", "permute", "contiguous", "expand", "expand_as",
                  "repeat", "repeat_interleave", "unsqueeze", "squeeze", "clone", "detach", "narrow", "select", "flip", "roll",
                  "masked_fill", "masked_scatter", "triu", "tril", "where", "clamp", "clamp_min", "clamp_max",
                  "sin", "cos", "sqrt", "rsqrt", "pow", "exp", "log", "sum", "mean", "cumsum", "prod", "max", "min"}
_TENSOR_FACTORIES = {"torch.empty", "torch.empty_like", "torch.ones", "torch.ones_like", "torch.zeros", "torch.zeros_like",
                     "torch.full", "torch.full_like", "torch.randn", "torch.randn_like", "torch.rand", "torch.arange",
                     "torch.tensor", "torch.as_tensor", "torch.asarray", "torch.from_numpy", "torch.linspace"}
_ATTENTION_REGISTRY = "transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS.get_interface"
_SELECTED_ATTENTION = "transformers.modeling_utils.AttentionInterface.selected_attention"


@lru_cache(maxsize=256)
def _parsed(module, text, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(text)
    definitions, aliases, assignments = {}, {}, {}
    package = module.split(".") if str(path or "").endswith("__init__.py") else module.split(".")[:-1]
    def imports(node):
        if isinstance(node, ast.Import):
            return {a.asname or a.name.split(".")[0]: a.name if a.asname else a.name.split(".")[0] for a in node.names}
        base = ".".join(package[:len(package)-node.level+1] + ([node.module] if node.module else [])) if node.level else node.module or ""
        return {a.asname or a.name: ".".join(filter(None, [base, a.name])) for a in node.names if a.name != "*"}
    def visit(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                definitions[node.name] = node
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                aliases.update(imports(node))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name): assignments[target.id] = node.value
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body)
                visit(node.orelse)
                if isinstance(node, ast.Try):
                    for handler in node.handlers: visit(handler.body)
    visit(tree.body)
    return definitions, aliases, assignments, text.splitlines(), hashlib.sha256(text.encode()).hexdigest()


def _is_known(value):
    return value is not _UNKNOWN and not isinstance(value, (TensorSpec, _Module, _Symbol, _Method, _Lambda, _Record))


def _literal_truth(value):
    if value is _UNKNOWN or isinstance(value, (TensorSpec, _Module, _Symbol, _Method, _Lambda, _Record, _DType, _Device)):
        return _UNKNOWN
    if isinstance(value, (bool, int, float, str, list, tuple, dict, range)) or value is None:
        return bool(value)
    return _UNKNOWN


class _Forward:
    def __init__(self, root, loader, model_id=None, max_calls=5000):
        self.root, self.loader = root, loader
        self.structure = root.get("structure")
        self.model_id = model_id or root.get("model_id")
        self.max_calls = max(1, int(max_calls))
        self.calls = 0
        self.sources = {}
        self.resolved = {}
        self.active = set()
        self.global_active = set()
        self.rows = {}
        self.issues = {}
        self.assumptions = []
        self.visited = set()
        self.truncated = False
        self.method = None
        self.attention_registry_evidence = []
        self.excluded = {}
        self.exclude_ids = set(root.get("exclude_instance_ids") or ())
        self.exclude_paths = tuple(str(path).rstrip(".") for path in root.get("exclude_instance_paths") or ())

    def load(self, module):
        if module in self.sources: return self.sources[module]
        self.sources[module] = None
        try:
            raw = self.loader(module)
            if not raw: return None
            get = raw.get if isinstance(raw, dict) else lambda k, default=None: getattr(raw, k, default)
            text, path = get("text", ""), get("path")
            definitions, aliases, assignments, lines, sha = _parsed(module, text, path)
            source = {"module": module, "definitions": definitions, "aliases": aliases, "assignments": assignments,
                      "lines": lines, "sha256": sha, "path": path, "url": get("url"), "revision": get("revision"),
                      "library_version": get("library_version") or get("version")}
            self.sources[module] = source
            return source
        except (OSError, ValueError, SyntaxError, TypeError):
            self.issue("source_unavailable_or_unparseable", module)
            return None

    def normalize_source(self, source):
        if "definitions" in source: return source
        module = source.get("module")
        loaded = self.load(module) if module else None
        if loaded: return loaded
        if source.get("lines"):
            text = "\n".join(source["lines"])
            definitions, aliases, assignments, lines, sha = _parsed(module or "local", text, source.get("path"))
            return {**source, "definitions": definitions, "aliases": aliases, "assignments": assignments, "lines": lines, "sha256": sha}
        return {**source, "definitions": source.get("classes", {}), "assignments": {}}

    def evidence(self, ctx, node):
        if ctx is None: return {}
        source, line = ctx.source, getattr(node, "lineno", None)
        lines = source.get("lines", [])
        return {"module": source.get("module"), "function": ctx.function, "line": line,
                "column": getattr(node, "col_offset", None), "path": source.get("path"), "url": source.get("url"),
                "source_sha256": source.get("sha256"), "revision": source.get("revision"),
                "module_path": ctx.owner.path if ctx.owner else None, "call_chain": list(ctx.chain[-16:]),
                "structural_multiplier": ctx.multiplier,
                "snippet": lines[line-1].strip()[:240] if line and line <= len(lines) else None}

    def issue(self, reason, target, ctx=None, node=None):
        ev = self.evidence(ctx, node)
        key = (reason, str(target), ev.get("module"), ev.get("line"), ev.get("module_path"))
        if key not in self.issues and len(self.issues) < 1000:
            self.issues[key] = {"reason": reason, "target": str(target)[:300], "evidence": ev}

    def emit(self, raw, operator, ctx, node, note=None):
        if not operator: return
        key = (raw, operator)
        row = self.rows.setdefault(key, {"model_id": self.model_id, "component": self.root.get("component", "model"),
            "config_file": self.root.get("config_file", "config.json"), "entry_module": self.root.get("module"),
            "entry_class": self.root.get("class_name"), "entry_method": self.method,
            "component_role": self.root.get("component_role"),
            "instance_path": self.root.get("instance_path") or self.root.get("path"),
            "scope": self.root.get("scope") or "network_forward_definition_subset", "basis": "network_forward",
            "raw_op": raw, "operator": operator, "count": 0, "evidence": [], "notes": []})
        row["count"] += ctx.multiplier
        ev = self.evidence(ctx, node)
        if len(row["evidence"]) < 32 and ev not in row["evidence"]: row["evidence"].append(ev)
        if note and note not in row["notes"]: row["notes"].append(note)

    def symbol(self, node, ctx):
        if isinstance(node, ast.Name):
            value = ctx.env.get(node.id)
            if isinstance(value, _Symbol): return value.name
            return ctx.source.get("aliases", {}).get(node.id, ctx.source["module"] + "." + node.id)
        if isinstance(node, ast.Attribute):
            base = self.symbol(node.value, ctx)
            return base + "." + node.attr if base else None
        return None

    def resolve(self, name, seen=None):
        if name in self.resolved: return self.resolved[name]
        seen = set() if seen is None else seen
        if name in seen: return None
        seen.add(name)
        parts = name.split(".")
        for cut in range(len(parts)-1, 0, -1):
            source = self.load(".".join(parts[:cut]))
            if not source: continue
            tail = parts[cut:]
            if len(tail) == 1 and tail[0] in source["definitions"]:
                result = source, source["definitions"][tail[0]]
                self.resolved[name] = result
                return result
            if tail[0] in source.get("aliases", {}):
                result = self.resolve(".".join([source["aliases"][tail[0]], *tail[1:]]), seen)
                self.resolved[name] = result
                return result
        self.resolved[name] = None
        return None

    def global_value(self, name, ctx):
        if name in ctx.source.get("aliases", {}): return _Symbol(ctx.source["aliases"][name])
        if name in ctx.source.get("definitions", {}): return _Symbol(ctx.source["module"] + "." + name)
        node = ctx.source.get("assignments", {}).get(name)
        key = (ctx.source["module"], name)
        if node is not None and key not in self.global_active:
            self.global_active.add(key)
            try: return self.expr(node, ctx)
            finally: self.global_active.remove(key)
        return _Symbol(ctx.source["module"] + "." + name)

    def value(self, raw, path=""):
        if isinstance(raw, _Instance):
            if raw.name and raw.name.endswith(".Parameter"): return TensorSpec()
            return _Module(raw, path or raw.name)
        if isinstance(raw, _Repeat): return _Repeat(self.value(raw.value, path + "[*]"), raw.count)
        if isinstance(raw, list):
            values = [self.value(value, f"{path}[{i}]") for i, value in enumerate(raw)]
            return _Sequential(values, path, id(raw)) if getattr(raw, "container_kind", None) == "sequential" else values
        if isinstance(raw, tuple): return tuple(self.value(value, f"{path}[{i}]") for i, value in enumerate(raw))
        if isinstance(raw, dict) and raw.get("kind") == "tensor":
            return TensorSpec(tuple(raw["shape"]) if isinstance(raw.get("shape"), (list, tuple)) else None,
                              raw.get("dtype"), raw.get("presence", True))
        if isinstance(raw, dict) and raw.get("kind") == "record":
            fields = raw.get("fields") or {}
            if isinstance(fields, (list, tuple)): fields = {name:{"kind":"tensor"} for name in fields}
            return _Record({name:self.value(value, path+"."+name) for name,value in fields.items()})
        if isinstance(raw, dict) and raw.get("kind") == "tuple":
            return [self.value(value, f"{path}[{i}]") for i,value in enumerate(raw.get("items") or [])]
        if type(raw).__name__ == "SymbolReference": return _Symbol(raw.name)
        if type(raw).__name__ == "BoundMethod": return _Method(self.value(raw.instance, path), raw.method)
        if type(raw).__name__ == "PartialCall":
            return _Partial(self.value(raw.function, path), [self.value(value, path) for value in raw.args],
                            {key:self.value(value,path) for key,value in raw.kwargs.items()})
        return raw

    def attribute(self, value, name, ctx, node):
        if isinstance(value, _Module):
            if name in value.overrides: return value.overrides[name]
            record = self.structure.context(value.instance) if self.structure else None
            members = (record or {}).get("env", {}).get("self", {})
            if isinstance(members, dict) and name in members:
                return self.value(members[name], value.path + "." + name)
            if name == "training":
                if "Inference mode: self.training=False" not in self.assumptions: self.assumptions.append("Inference mode: self.training=False")
                return False
            if name in {"weight", "bias"} and value.instance.name.startswith("torch.nn."):
                return TensorSpec()
            if name in {"dtype", "device"}:
                return _DType() if name == "dtype" else _Device()
            resolved = self.structure.resolve_method(value.instance, name) if self.structure else None
            if resolved:
                # A property may evaluate to None or another dynamic value;
                # treating its getter as a bound method would falsify guards.
                if any(isinstance(decorator, ast.Name) and decorator.id == "property" for decorator in resolved[1].decorator_list):
                    self.issue("property_value_unresolved", value.instance.name + "." + name, ctx, node)
                    return _UNKNOWN
                return _Method(value, name)
            self.issue("module_attribute_unresolved", value.instance.name + "." + name, ctx, node)
            return _UNKNOWN
        if isinstance(value, TensorSpec):
            if name == "dtype": return _DType(value.dtype)
            if name == "device": return _Device()
            if name == "shape": return value.shape if value.shape is not None else _UNKNOWN
            if name in {"ndim", "ndimension"}: return len(value.shape) if value.shape is not None else _UNKNOWN
            return _Method(value, name)
        if isinstance(value, _Record): return value.fields.get(name, _UNKNOWN)
        if isinstance(value, dict):
            if name in value: return self.value(value[name], name)
            if name in {"get", "items", "keys", "values", "pop", "update", "copy"}: return _Method(value, name)
            return _UNKNOWN
        if isinstance(value, (list, tuple, str)):
            return _Method(value, name)
        if isinstance(value, _Symbol):
            raw = value.name + "." + name
            if raw.startswith("torch.") and name in _DTYPE_NAMES: return _DType(name)
            return _Symbol(raw)
        return _UNKNOWN

    def expr(self, node, ctx):
        if node is None: return _UNKNOWN
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.Name):
            if node.id in ctx.env: return ctx.env[node.id]
            if node.id in _BUILTINS: return _Symbol("builtins." + node.id)
            return self.global_value(node.id, ctx)
        if isinstance(node, ast.Attribute): return self.attribute(self.expr(node.value, ctx), node.attr, ctx, node)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return [self.expr(value, ctx) for value in node.elts]
        if isinstance(node, ast.Dict):
            result = {}
            for key, value in zip(node.keys, node.values):
                k, v = self.expr(key, ctx), self.expr(value, ctx)
                if key is None and isinstance(v, dict): result.update(v)
                elif isinstance(k, (str, int, float, bool, type(None))): result[k] = v
            return result
        if isinstance(node, ast.Starred): return self.expr(node.value, ctx)
        if isinstance(node, ast.Subscript):
            value, index = self.expr(node.value, ctx), self.expr(node.slice, ctx)
            if isinstance(value, _Record):
                if isinstance(index, int):
                    values = list(value.fields.values())
                    return values[index] if -len(values) <= index < len(values) else _UNKNOWN
                return value.fields.get(index, _UNKNOWN) if isinstance(index, str) else _UNKNOWN
            if isinstance(value, TensorSpec): return TensorSpec(dtype=value.dtype)
            if isinstance(value, (list, tuple)):
                items = self.sequence(value)
                if isinstance(index, slice): return self.slice_items(items, index)
                if isinstance(index, int):
                    total = sum(count for _, count in items)
                    index = index if index >= 0 else total + index
                    for item, count in items:
                        if 0 <= index < count: return item
                        index -= count
                self.issue("dynamic_sequence_index", ast.unparse(node)[:160], ctx, node)
                return _UNKNOWN
            if isinstance(value, dict) and isinstance(index, (str, int, float, bool, type(None))): return self.value(value.get(index, _UNKNOWN))
            return _UNKNOWN
        if isinstance(node, ast.Slice):
            values = [self.expr(part, ctx) if part is not None else None for part in (node.lower, node.upper, node.step)]
            return slice(*values) if all(value is None or isinstance(value, int) for value in values) and values[2] != 0 else _UNKNOWN
        if isinstance(node, ast.Call):
            args = []
            for arg in node.args:
                value = self.expr(arg, ctx)
                if isinstance(arg, ast.Starred) and isinstance(value, (list, tuple)): args.extend(value)
                elif isinstance(arg, ast.Starred): self.issue("argument_unpack_unresolved", ast.unparse(arg), ctx, arg)
                else: args.append(value)
            kwargs = {}
            for keyword in node.keywords:
                value = self.expr(keyword.value, ctx)
                if keyword.arg is None and isinstance(value, dict): kwargs.update(value)
                elif keyword.arg is not None: kwargs[keyword.arg] = value
            return self.call(self.expr(node.func, ctx), args, kwargs, ctx, node)
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left, ctx), self.expr(node.right, ctx)
            if isinstance(node.op, ast.MatMult) and (isinstance(left, TensorSpec) or isinstance(right, TensorSpec)):
                self.emit("torch.Tensor.matmul", "MatMul", ctx, node, "Python @ dispatch on an inferred tensor value.")
            if isinstance(left, TensorSpec) or isinstance(right, TensorSpec): return TensorSpec()
            if _is_known(left) and _is_known(right):
                try:
                    if isinstance(node.op, ast.Add): return left + right
                    if isinstance(node.op, ast.Sub): return left - right
                    if isinstance(node.op, ast.Mult): return left * right
                    if isinstance(node.op, ast.Div): return left / right
                    if isinstance(node.op, ast.FloorDiv): return left // right
                    if isinstance(node.op, ast.Mod): return left % right
                    if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) < 64: return left ** right
                    if isinstance(node.op, ast.BitOr): return left | right
                    if isinstance(node.op, ast.BitAnd): return left & right
                except (ValueError, TypeError, ZeroDivisionError, OverflowError): pass
            return _UNKNOWN
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand, ctx)
            if isinstance(node.op, ast.Not):
                truth = _literal_truth(value)
                return not truth if truth is not _UNKNOWN else _UNKNOWN
            if isinstance(value, (int, float)):
                if isinstance(node.op, ast.USub): return -value
                if isinstance(node.op, ast.UAdd): return value
            return value if isinstance(value, TensorSpec) else _UNKNOWN
        if isinstance(node, ast.BoolOp):
            unknown = False
            for child in node.values:
                value = self.expr(child, ctx)
                truth = _literal_truth(value)
                if truth is _UNKNOWN: unknown = True
                elif isinstance(node.op, ast.And) and not truth: return False
                elif isinstance(node.op, ast.Or) and truth: return True
            return _UNKNOWN if unknown else isinstance(node.op, ast.And)
        if isinstance(node, ast.Compare):
            left = self.expr(node.left, ctx)
            for op, child in zip(node.ops, node.comparators):
                right = self.expr(child, ctx)
                result = self.compare(left, right, op)
                if result is _UNKNOWN: return _UNKNOWN
                if not result: return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            truth = _literal_truth(self.expr(node.test, ctx))
            if truth is _UNKNOWN:
                self.issue("conditional_expression_unresolved", ast.unparse(node.test), ctx, node)
                return _UNKNOWN
            return self.expr(node.body if truth else node.orelse, ctx)
        if isinstance(node, ast.NamedExpr):
            value = self.expr(node.value, ctx)
            self.bind(node.target, value, ctx)
            return value
        if isinstance(node, ast.Lambda): return _Lambda(node, ctx)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            if len(node.generators) != 1:
                self.issue("nested_comprehension_unresolved", "comprehension", ctx, node)
                return _UNKNOWN
            generator = node.generators[0]
            values = self.sequence(self.expr(generator.iter, ctx))
            if values is None:
                self.issue("comprehension_length_unresolved", ast.unparse(generator.iter), ctx, node)
                return _UNKNOWN
            result = []
            for value, repeat in values:
                nested = self.nested(ctx, repeat)
                self.bind(generator.target, value, nested)
                if generator.ifs:
                    tests = [_literal_truth(self.expr(test, nested)) for test in generator.ifs]
                    if any(test is _UNKNOWN for test in tests):
                        self.issue("comprehension_filter_unresolved", "filter", ctx, node)
                        continue
                    if not all(tests): continue
                item = self.expr(node.elt, nested)
                result.append(_Repeat(item, repeat) if repeat != 1 else item)
            return result
        return _UNKNOWN

    def compare(self, left, right, op):
        if isinstance(op, (ast.Is, ast.IsNot)) and (left is None or right is None):
            value = right if left is None else left
            if isinstance(value, TensorSpec):
                result = False if value.presence is True else _UNKNOWN
            elif value is _UNKNOWN: result = _UNKNOWN
            else: result = value is None
            return not result if isinstance(op, ast.IsNot) and result is not _UNKNOWN else result
        if not _is_known(left) or not _is_known(right): return _UNKNOWN
        try:
            if isinstance(op, (ast.Eq, ast.Is)): return left == right
            if isinstance(op, (ast.NotEq, ast.IsNot)): return left != right
            if isinstance(op, ast.Lt): return left < right
            if isinstance(op, ast.LtE): return left <= right
            if isinstance(op, ast.Gt): return left > right
            if isinstance(op, ast.GtE): return left >= right
            if isinstance(op, ast.In): return left in right
            if isinstance(op, ast.NotIn): return left not in right
        except (TypeError, ValueError): pass
        return _UNKNOWN

    def sequence(self, value):
        if isinstance(value, _Sequential): return self.sequence(value.items)
        if isinstance(value, _Repeat): return [(value.value, value.count)]
        if isinstance(value, range):
            if len(value) > self.max_calls:
                self.issue("loop_length_exceeds_budget", len(value))
                return None
            return [(item, 1) for item in value]
        if isinstance(value, (list, tuple)):
            return [(item.value, item.count) if isinstance(item, _Repeat) else (item, 1) for item in value]
        if isinstance(value, dict): return [(key, 1) for key in value]
        return None

    def slice_items(self, items, selection):
        if items is None: return _UNKNOWN
        total = sum(count for _, count in items)
        start, stop, step = selection.indices(total)
        if step != 1:
            if total > self.max_calls: return _UNKNOWN
            return [item for item, count in items for _ in range(count)][selection]
        result, position = [], 0
        for item, count in items:
            amount = max(0, min(position+count, stop)-max(position, start))
            if amount: result.append(_Repeat(item, amount) if amount != 1 else item)
            position += count
        return result

    def call(self, target, args, kwargs, ctx, node):
        if isinstance(target, _Partial):
            return self.call(target.function, [*target.args, *args], {**target.kwargs, **kwargs}, ctx, node)
        if isinstance(target, _Sequential):
            boundary = self.excluded_value(target.identity, target.path, "torch.nn.Sequential", "forward", ctx, node)
            if boundary is not _UNKNOWN:
                return boundary
            value = args[0] if args else _UNKNOWN
            for module, repeat in self.sequence(target.items) or []:
                value = self.call(module, [value], {}, self.nested(ctx, repeat), node)
            return value
        if isinstance(target, _Module):
            return self.module_call(target, "forward", args, kwargs, ctx, node)
        if isinstance(target, _Method):
            if isinstance(target.value, _Module): return self.module_call(target.value, target.name, args, kwargs, ctx, node)
            return self.method_call(target.value, target.name, args, kwargs, ctx, node)
        if isinstance(target, _Lambda):
            env = dict(target.context.env)
            for i, param in enumerate(target.node.args.args): env[param.arg] = args[i] if i < len(args) else kwargs.get(param.arg, _UNKNOWN)
            return self.expr(target.node.body, _Context(target.context.source, "<lambda>", env, target.context.owner, ctx.chain, ctx.multiplier))
        if not isinstance(target, _Symbol):
            self.issue("dynamic_callable_unresolved", ast.unparse(node.func)[:180], ctx, node)
            return _UNKNOWN
        raw = target.name
        if raw.startswith("builtins."): return self.builtin(raw.split(".")[-1], args, kwargs, ctx, node)
        if raw in _METADATA_TORCH or raw.startswith(_RUNTIME_PREFIXES) or raw.startswith(("torch._assert", "torch._check")):
            return _DType() if "dtype" in raw else _UNKNOWN
        explicit_dtype = isinstance(kwargs.get("dtype"), _DType) or any(isinstance(value, _DType) for value in args)
        if raw == _SELECTED_ATTENTION:
            values = args[1:4] if args and isinstance(args[0], _Module) else args[:3]
            if len(values) < 3:
                values = [kwargs.get(name, _UNKNOWN) for name in ("query", "key", "value")]
                recognized = all(name in kwargs for name in ("query", "key", "value"))
            else:
                recognized = all(isinstance(value, TensorSpec) for value in values)
                if not recognized:
                    expressions = node.args[1:4] if args and isinstance(args[0], _Module) else node.args[:3]
                    recognized = len(expressions) == 3 and all(
                        isinstance(expr, ast.Name) and any(token in expr.id.lower() for token in ("query", "key", "value"))
                        for expr in expressions)
            if not recognized:
                self.issue("attention_qkv_binding_unresolved", raw, ctx, node)
                return _UNKNOWN
            self.emit(raw, "Attention", ctx, node,
                      "Verified Transformers attention registry and eager fallback establish one logical Q/K/V attention call; backend and its primitive decomposition remain unspecified.")
            row = self.rows.get((raw, "Attention"))
            if row:
                for item in self.attention_registry_evidence:
                    if len(row["evidence"]) < 32 and item not in row["evidence"]: row["evidence"].append(item)
            return [TensorSpec(), TensorSpec()]
        operator = operator_for_api(raw, explicit_dtype=explicit_dtype)
        if (operator and raw.rsplit(".", 1)[-1][:1].isupper()
                and raw.startswith(("torch.nn.", "torch.ao.nn.", "bitsandbytes.nn.", "awq.modules."))):
            # A module constructor inside forward binds an object. Its forward
            # contributes only if that object is subsequently invoked.
            return _Module(_Instance(raw, args, kwargs), (ctx.owner.path + ".<local>" if ctx.owner else raw))
        if operator:
            self.emit(raw, operator, ctx, node)
            return TensorSpec()
        if raw in _TENSOR_FACTORIES: return TensorSpec()
        if raw.startswith("torch.") and raw.rsplit(".", 1)[-1] in {"stack", "split", "chunk", "unbind"}:
            if raw.endswith(".stack"): return TensorSpec()
            parts = args[1] if len(args) > 1 else kwargs.get("chunks")
            return [TensorSpec() for _ in range(parts)] if isinstance(parts, int) and 0 <= parts <= 256 and raw.endswith(".chunk") else TensorSpec()
        if raw.startswith("torch.") and raw.rsplit(".", 1)[-1] in _SHAPE_METHODS: return TensorSpec()
        # An explicitly selected registry fallback is followed only for eager.
        if raw.endswith(".get_interface") and len(args) >= 2:
            if raw == _ATTENTION_REGISTRY and isinstance(args[1], _Symbol) and self.verified_attention_fallback(args[1].name):
                self.attention_registry_evidence.append({**self.evidence(ctx,node), "verified_fallback":args[1].name,
                                                         "reason":"exact_transformers_attention_registry"})
                return _Symbol(_SELECTED_ATTENTION)
            if args[0] == "eager" and isinstance(args[1], _Symbol): return args[1]
            self.issue("attention_backend_selection_unresolved", raw, ctx, node)
            return _UNKNOWN
        resolved = self.resolve(raw)
        if resolved and isinstance(resolved[1], (ast.FunctionDef, ast.AsyncFunctionDef)):
            return self.invoke(resolved[0], resolved[1], None, args, kwargs, ctx)
        if resolved and isinstance(resolved[1], ast.ClassDef):
            if "Output" in resolved[1].name:
                return _Record(kwargs)
            return _Module(_Instance(raw, args, kwargs), (ctx.owner.path + ".<local>" if ctx.owner else raw))
        # Calls to intentionally excluded Torch arithmetic/shape APIs preserve
        # tensor flow but do not become new operator categories.
        if raw.startswith("torch.") and raw.rsplit(".", 1)[-1] in {"add", "sub", "mul", "div", "pow", "sin", "cos", "rsqrt", "sqrt", "exp", "log", "mean", "sum", "amax", "amin", "where", "triu", "tril", "cumsum", "outer", "polar", "view_as_real", "view_as_complex"}:
            return TensorSpec()
        self.issue("function_source_or_api_unresolved", raw, ctx, node)
        return _UNKNOWN

    def verified_attention_fallback(self, symbol):
        resolved = self.resolve(symbol)
        if not resolved or not isinstance(resolved[1], (ast.FunctionDef, ast.AsyncFunctionDef)) or resolved[1].name != "eager_attention_forward":
            return False
        source, fn = resolved
        aliases = source.get("aliases", {})
        def name(node):
            if isinstance(node, ast.Name): return aliases.get(node.id, node.id)
            if isinstance(node, ast.Attribute): return name(node.value)+"."+node.attr
            return ""
        calls = {name(node.func) for node in ast.walk(fn) if isinstance(node, ast.Call)}
        direct = "torch.nn.functional.scaled_dot_product_attention" in calls
        eager = bool(calls & {"torch.matmul", "torch.bmm"}) and bool(calls & {"torch.nn.functional.softmax", "torch.softmax"})
        params = {arg.arg for arg in [*fn.args.posonlyargs,*fn.args.args]}
        return (direct or eager) and {"query", "key", "value"} <= params

    def module_call(self, module, method, args, kwargs, ctx, node):
        boundary = self.excluded_boundary(module, method, ctx, node)
        if boundary is not _UNKNOWN:
            return boundary
        raw = module.instance.name
        # These are intentional common-operator boundaries, with no primitive
        # decomposition added to the same inventory.
        common = operator_for_api(raw)
        if common in {"Attention", "QLinear", "LSTM", "GRU", "RNN"} and method in {"forward", "__call__"}:
            self.emit(raw, common, ctx, node, "Common-operator API boundary; internal primitives are not added again.")
            return TensorSpec()
        resolved = self.structure.resolve_method(module.instance, method) if self.structure else None
        if resolved is None and method == "forward" and self.structure:
            resolved = self.structure.resolve_method(module.instance, "__call__")
        if resolved:
            source, function, constructor_env = resolved
            return self.invoke(self.normalize_source(source), function, module, args, kwargs, ctx, constructor_env=constructor_env)
        if common and method in {"forward", "__call__"}:
            self.emit(raw, common, ctx, node, "Resolved standard module API; forward source was unavailable, so its common operator is retained as one boundary.")
            self.issue("standard_module_forward_source_unavailable", raw, ctx, node)
            return TensorSpec()
        self.issue("module_method_unresolved", raw + "." + method, ctx, node)
        return _UNKNOWN

    def excluded_boundary(self, module, method, ctx, node):
        """Preserve component flow while leaving its operations to its own root."""
        return self.excluded_value(id(module.instance), module.path, module.instance.name, method, ctx, node)

    def excluded_value(self, identity, path, class_name, method, ctx, node):
        path_match = next((boundary for boundary in self.exclude_paths if path == boundary or
                           path.startswith(boundary+".") or path.startswith(boundary+"[")), None)
        if identity not in self.exclude_ids and path_match is None:
            return _UNKNOWN
        specs = self.root.get("excluded_output_specs") or {}
        spec = specs.get(identity, specs.get(str(identity), specs.get(path, specs.get(path_match))))
        if spec is None:
            spec = {"kind":"tensor", "presence":None}
        key = (identity, path, method)
        row = self.excluded.setdefault(key, {"reason":"excluded_component_boundary", "instance_path":path,
                      "class_name":class_name, "method":method, "definition_calls":0,
                      "output_spec":spec, "evidence":[]})
        row["definition_calls"] += ctx.multiplier
        ev = self.evidence(ctx,node)
        if len(row["evidence"]) < 8 and ev not in row["evidence"]: row["evidence"].append(ev)
        return self.value(spec, path+".<output>")

    def method_call(self, value, method, args, kwargs, ctx, node):
        if isinstance(value, TensorSpec):
            raw = "torch.Tensor." + method
            explicit_dtype = method == "type_as" and args and isinstance(args[0], TensorSpec)
            explicit_dtype |= isinstance(kwargs.get("dtype"), _DType) or any(isinstance(item, _DType) for item in args)
            operator = operator_for_api(raw, explicit_dtype=bool(explicit_dtype))
            if operator: self.emit(raw, operator, ctx, node)
            if method in {"size", "shape"}:
                if value.shape is None: return _UNKNOWN
                return value.shape[args[0]] if args and isinstance(args[0], int) else value.shape
            if method in {"dim", "ndimension"}: return len(value.shape) if value.shape is not None else _UNKNOWN
            if method in {"numel", "item", "tolist", "all", "any", "is_contiguous"}: return _UNKNOWN
            if method == "chunk" and args and isinstance(args[0], int) and 0 <= args[0] <= 256:
                return [TensorSpec(dtype=value.dtype) for _ in range(args[0])]
            if method in {"split", "unbind"}: return TensorSpec(dtype=value.dtype)
            if operator or method.rstrip("_") in _SHAPE_METHODS or method in {"to", "type", "type_as", "new_zeros", "new_empty", "new_ones", "new_full"}:
                return TensorSpec(dtype=value.dtype)
            self.issue("tensor_method_unresolved", raw, ctx, node)
            return TensorSpec(dtype=value.dtype)
        if isinstance(value, dict):
            if method == "get" and args and isinstance(args[0], (str, int)):
                return value.get(args[0], args[1] if len(args) > 1 else None)
            if method == "pop" and args and isinstance(args[0], (str, int)):
                return value.pop(args[0], args[1] if len(args) > 1 else _UNKNOWN)
            if method == "items": return list(value.items())
            if method == "keys": return list(value)
            if method == "values": return list(value.values())
            if method == "copy": return dict(value)
            if method == "update":
                if args and isinstance(args[0], dict): value.update(args[0])
                value.update(kwargs)
                return None
        if isinstance(value, list):
            if method == "append" and args: value.append(args[0]); return None
            if method == "extend" and args and isinstance(args[0], (list, tuple)): value.extend(args[0]); return None
        self.issue("object_method_unresolved", method, ctx, node)
        return _UNKNOWN

    def builtin(self, name, args, kwargs, ctx, node):
        if name == "len" and args:
            seq = self.sequence(args[0])
            if seq is not None: return sum(n for _, n in seq)
            if isinstance(args[0], str): return len(args[0])
        if name == "range" and all(isinstance(arg, int) and not isinstance(arg, bool) for arg in args):
            try: return range(*args)
            except (TypeError, ValueError): return _UNKNOWN
        if name in {"list", "tuple", "set", "iter", "reversed"}:
            if not args: return []
            if isinstance(args[0], (list, tuple, range, dict)):
                value = list(args[0])
                return list(reversed(value)) if name == "reversed" else value
        if name == "dict": return {**(args[0] if args and isinstance(args[0], dict) else {}), **kwargs}
        if name == "enumerate" and args:
            seq = self.sequence(args[0])
            if seq is None: return _UNKNOWN
            result, index = [], args[1] if len(args) > 1 and isinstance(args[1], int) else 0
            for item, count in seq:
                pair = [index if count == 1 else _UNKNOWN, item]
                result.append(_Repeat(pair, count) if count != 1 else pair)
                index += count
            return result
        if name == "zip" and args:
            seqs = [self.sequence(value) for value in args]
            if any(seq is None for seq in seqs): return _UNKNOWN
            if any(sum(n for _, n in seq) > self.max_calls for seq in seqs): return _UNKNOWN
            expanded = [[value for value, repeat in seq for _ in range(repeat)] for seq in seqs]
            return [list(row) for row in zip(*expanded)]
        if name in {"getattr", "hasattr"} and len(args) >= 2 and isinstance(args[1], str):
            value = self.attribute(args[0], args[1], ctx, node)
            if name == "hasattr": return _UNKNOWN if isinstance(value, _Method) or value is _UNKNOWN else True
            return args[2] if value is _UNKNOWN and len(args) > 2 else value
        if name == "setattr" and len(args) >= 3 and isinstance(args[0], _Module) and isinstance(args[1], str):
            args[0].overrides[args[1]] = args[2]
            return None
        if name == "isinstance" and len(args) >= 2:
            target = args[1].name.rsplit(".", 1)[-1] if isinstance(args[1], _Symbol) else None
            if isinstance(args[0], TensorSpec) and target in {"Tensor", "FloatTensor", "LongTensor"}: return True
            if target in {"int", "float", "str", "bool", "list", "tuple", "dict"} and _is_known(args[0]):
                return isinstance(args[0], {"int":int,"float":float,"str":str,"bool":bool,"list":list,"tuple":tuple,"dict":dict}[target])
            return _UNKNOWN
        if name == "super" and ctx.owner:
            # Resolver supplies exact base dispatch if available.
            method = getattr(self.structure, "super_instance", None)
            if method:
                return self.value(method(ctx.owner.instance, ctx.source["module"], ctx.function), ctx.owner.path)
            self.issue("super_dispatch_unresolved", ctx.function, ctx, node)
            return _UNKNOWN
        if name in {"int", "float", "str", "bool"} and args and _is_known(args[0]):
            try: return {"int":int,"float":float,"str":str,"bool":bool}[name](args[0])
            except (ValueError, TypeError): return _UNKNOWN
        if name in {"min", "max", "sum", "all", "any"}:
            values = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
            if all(_is_known(value) for value in values):
                try: return {"min":min,"max":max,"sum":sum,"all":all,"any":any}[name](values)
                except (ValueError, TypeError): return _UNKNOWN
        if name == "abs" and args and isinstance(args[0], (int, float)): return abs(args[0])
        if name == "slice" and all(arg is None or isinstance(arg, int) for arg in args):
            try: return slice(*args)
            except TypeError: return _UNKNOWN
        if name == "print": return None
        return _UNKNOWN

    def bind(self, target, value, ctx):
        if isinstance(target, ast.Name): ctx.env[target.id] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            for i, child in enumerate(target.elts):
                item = value[i] if isinstance(value, (list, tuple)) and i < len(value) else TensorSpec() if isinstance(value, TensorSpec) else _UNKNOWN
                self.bind(child, item, ctx)
        elif isinstance(target, ast.Attribute):
            owner = self.expr(target.value, ctx)
            if isinstance(owner, _Module): owner.overrides[target.attr] = value
        elif isinstance(target, ast.Subscript):
            owner, key = self.expr(target.value, ctx), self.expr(target.slice, ctx)
            if isinstance(owner, dict) and isinstance(key, (str, int)): owner[key] = value

    def nested(self, ctx, multiplier=1):
        return _Context(ctx.source, ctx.function, dict(ctx.env), ctx.owner, ctx.chain, ctx.multiplier*multiplier)

    def statements(self, body, ctx):
        for node in body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = self.expr(node.value, ctx)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]: self.bind(target, value, ctx)
            elif isinstance(node, ast.AugAssign):
                value = self.expr(ast.copy_location(ast.BinOp(left=node.target, op=node.op, right=node.value), node), ctx)
                self.bind(node.target, value, ctx)
            elif isinstance(node, ast.Expr): self.expr(node.value, ctx)
            elif isinstance(node, ast.Return): return _Result(self.expr(node.value, ctx), returned=True)
            elif isinstance(node, ast.Raise): return _Result(stopped=True)
            elif isinstance(node, ast.If):
                truth = _literal_truth(self.expr(node.test, ctx))
                if truth is _UNKNOWN:
                    self.issue("data_or_unresolved_branch", ast.unparse(node.test), ctx, node)
                    branches = [*node.body, *node.orelse]
                    # Guard raises do not define a network path. Continue only
                    # under the stated valid-input assumption.
                    if any(isinstance(child, ast.Return) for statement in branches for child in ast.walk(statement)):
                        self.issue("remaining_path_after_unknown_return", ctx.function, ctx, node)
                        return _Result(stopped=True)
                    if any(isinstance(child, ast.Raise) for statement in branches for child in ast.walk(statement)):
                        note = "Counts assume input validation guards pass; unresolved guards remain listed."
                        if note not in self.assumptions: self.assumptions.append(note)
                    for statement in branches:
                        for child in ast.walk(statement):
                            if isinstance(child, (ast.Assign, ast.AnnAssign)):
                                for target in child.targets if isinstance(child, ast.Assign) else [child.target]: self.bind(target, _UNKNOWN, ctx)
                    continue
                result = self.statements(node.body if truth else node.orelse, ctx)
                if result.returned or result.stopped: return result
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                items = self.sequence(self.expr(node.iter, ctx))
                if items is None:
                    self.issue("loop_length_or_members_unresolved", ast.unparse(node.iter), ctx, node)
                    continue
                for item, repeat in items:
                    if repeat <= 0: continue
                    nested = self.nested(ctx, repeat)
                    self.bind(node.target, item, nested)
                    result = self.statements(node.body, nested)
                    if result.returned:
                        if repeat == 1: return result
                        self.issue("return_inside_repeated_loop", ctx.function, ctx, node)
                        return _Result(stopped=True)
                    if result.stopped: break
                    ctx.env.update(nested.env)
                result = self.statements(node.orelse, ctx)
                if result.returned or result.stopped: return result
            elif isinstance(node, ast.While):
                truth = _literal_truth(self.expr(node.test, ctx))
                if truth is False: continue
                self.issue("while_loop_not_unrolled", ast.unparse(node.test), ctx, node)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                # Autocast/no_grad are execution contexts, not additional ops.
                # No context manager is executed by this interpreter.
                for item in node.items:
                    if item.optional_vars: self.bind(item.optional_vars, _UNKNOWN, ctx)
                result = self.statements(node.body, ctx)
                if result.returned or result.stopped: return result
            elif isinstance(node, ast.Try):
                self.issue("exception_control_flow_unresolved", ctx.function, ctx, node)
            elif isinstance(node, ast.Assert):
                if _literal_truth(self.expr(node.test, ctx)) is _UNKNOWN:
                    self.issue("input_assertion_unresolved", ast.unparse(node.test), ctx, node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                source = self.load(ctx.source["module"])
                if isinstance(node, ast.Import):
                    for alias in node.names: ctx.env[alias.asname or alias.name.split(".")[0]] = _Symbol(alias.name if alias.asname else alias.name.split(".")[0])
                else:
                    package = ctx.source["module"].split(".")[:-1]
                    base = ".".join(package[:len(package)-node.level+1] + ([node.module] if node.module else [])) if node.level else node.module or ""
                    for alias in node.names:
                        if alias.name != "*": ctx.env[alias.asname or alias.name] = _Symbol(".".join(filter(None, [base, alias.name])))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ctx.env[node.name] = _Symbol(ctx.source["module"] + "." + node.name)
                self.issue("nested_function_closure_unresolved", node.name, ctx, node)
            elif isinstance(node, ast.Break): return _Result(stopped=True)
            elif isinstance(node, ast.Continue): return _Result(stopped=True)
        return _Result()

    def invoke(self, source, fn, owner, args, kwargs, caller=None, constructor_env=None):
        self.calls += 1
        name = source["module"] + "." + (owner.instance.name.rsplit(".", 1)[-1] + "." if owner else "") + fn.name
        if self.calls > self.max_calls:
            self.truncated = True
            self.issue("forward_call_budget_exhausted", name, caller, fn)
            return _UNKNOWN
        key = (id(owner.instance) if owner else None, source["module"], fn.lineno)
        if key in self.active:
            self.issue("recursive_forward_not_unrolled", name, caller, fn)
            return _UNKNOWN
        self.active.add(key)
        self.visited.add(name)
        env = {}
        params = [*fn.args.posonlyargs, *fn.args.args]
        if owner and params and params[0].arg in {"self", "cls"}: env[params.pop(0).arg] = owner
        defaults = dict(zip([p.arg for p in params][-len(fn.args.defaults):], fn.args.defaults)) if fn.args.defaults else {}
        ctx = _Context(source, name, env, owner, (caller.chain if caller else ()) + (name,), caller.multiplier if caller else 1)
        for i, param in enumerate(params):
            env[param.arg] = kwargs.get(param.arg, args[i] if i < len(args) else self.expr(defaults.get(param.arg), ctx))
        for param, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults): env[param.arg] = kwargs.get(param.arg, self.expr(default, ctx))
        if fn.args.vararg: env[fn.args.vararg.arg] = list(args[len(params):])
        if fn.args.kwarg: env[fn.args.kwarg.arg] = {k:v for k,v in kwargs.items() if k not in {p.arg for p in [*params,*fn.args.kwonlyargs]}}
        try:
            result = self.statements(fn.body, ctx)
            return result.value
        finally: self.active.remove(key)

    def run(self, method, inputs=None):
        self.method = method
        instance = self.root.get("instance")
        if isinstance(instance, list) and getattr(instance, "container_kind", None) == "sequential":
            return self.run_sequential(instance, method, inputs)
        if not isinstance(instance, _Instance) or self.structure is None:
            self.issue("network_root_unavailable", self.root.get("class_name"))
            return self.result()
        resolved = self.structure.resolve_method(instance, method)
        if not resolved:
            self.issue("entry_method_unavailable", instance.name + "." + method)
            return self.result()
        source, fn, constructor_env = resolved
        source = self.normalize_source(source)
        owner = _Module(instance, self.root.get("instance_path") or self.root.get("path") or self.root.get("component") or "model")
        params = [*fn.args.posonlyargs, *fn.args.args]
        if params and params[0].arg in {"self", "cls"}: params = params[1:]
        defaults = dict(zip([p.arg for p in params][-len(fn.args.defaults):], fn.args.defaults)) if fn.args.defaults else {}
        defaults.update({p.arg:d for p,d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is not None})
        provided = dict(self.root.get("input_bindings") or {})
        provided.update(inputs or {})
        kwargs = {}
        allparams = [*params, *fn.args.kwonlyargs]
        for param in allparams:
            name = param.arg
            if name in provided:
                kwargs[name] = self.value(provided[name])
                self.assumptions.append(f"Explicit input binding: {name}")
                continue
            if name in {"use_cache", "output_attentions", "output_hidden_states"}:
                kwargs[name] = False
                self.assumptions.append(f"Declared inference control: {name}=False")
                continue
            annotation = ast.unparse(param.annotation) if param.annotation else ""
            default = defaults.get(name)
            tensor_like = "Tensor" in annotation or name in _TENSOR_NAMES
            if tensor_like:
                presence = None if isinstance(default, ast.Constant) and default.value is None else True
                kwargs[name] = TensorSpec(presence=presence)
                self.assumptions.append(f"{name}: symbolic tensor" + (" with unresolved optional presence" if presence is None else ""))
            elif isinstance(default, ast.Constant): kwargs[name] = default.value
            else: kwargs[name] = _UNKNOWN
        self.invoke(source, fn, owner, [], kwargs, constructor_env=constructor_env)
        return self.result()

    def run_sequential(self, instance, method, inputs):
        if method not in {"forward", "__call__"}:
            self.issue("entry_method_unavailable", "torch.nn.Sequential."+method)
            return self.result()
        source = self.load("torch.nn.modules.container")
        cls = (source or {}).get("definitions", {}).get("Sequential")
        function = next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward"), None) if cls else None
        if function is None:
            self.issue("sequential_forward_source_unavailable", "torch.nn.Sequential.forward")
            return self.result()
        provided = dict(self.root.get("input_bindings") or {})
        provided.update(inputs or {})
        keys = [key for key in ("input", "hidden_states", "x", "inputs") if key in provided]
        if keys:
            value = self.value(provided[keys[0]])
            self.assumptions.append("Explicit sequential input binding: "+keys[0])
        else:
            value = TensorSpec()
            self.assumptions.append("Sequential input: required symbolic tensor")
        path = self.root.get("instance_path") or self.root.get("path") or self.root.get("component") or "model"
        name = "torch.nn.modules.container.Sequential.forward"
        ctx = _Context(source, name, {}, None, (name,))
        self.visited.add(name)
        self.call(self.value(instance,path), [value], {}, ctx, function)
        return self.result()

    def result(self):
        rows = sorted(self.rows.values(), key=lambda row: (row["operator"], row["raw_op"]))
        return {"counts": rows, "issues": list(self.issues.values()), "input_assumptions": self.assumptions,
                "excluded_boundaries":list(self.excluded.values()),
                "coverage": {"status": "truncated" if self.truncated else "partial" if self.issues else "resolved_static_paths",
                             "operator_types": len({row["operator"] for row in rows}), "resolved_function_definitions": len(self.visited),
                             "forward_call_expansions": self.calls, "unresolved_count": len(self.issues),
                             "excluded_component_boundaries":len(self.excluded),
                             "source_executed": False, "torch_export_used": False, "weights_loaded": False,
                             "full_network_guarantee": False},
                "scope": {"component": self.root.get("component"), "config_file": self.root.get("config_file"),
                          "component_role":self.root.get("component_role"),
                          "instance_path":self.root.get("instance_path") or self.root.get("path"),
                          "count_scope":self.root.get("scope") or "network_forward_definition_subset",
                          "entry_module": self.root.get("module"), "entry_class": self.root.get("class_name"),
                          "entry_method": self.method, "analysis_role": self.root.get("analysis_role")}}


def trace_resolved_root(root: dict, load_module, *, model_id: str | None = None, max_calls: int = 5000,
                        inputs: dict | None = None) -> dict:
    """Analyze each selected method independently; never sum encode with decode."""
    methods = root.get("entry_methods") or root.get("method_names") or ("forward",)
    if isinstance(methods, str): methods = [methods]
    results = [_Forward(root, load_module, model_id, max_calls).run(method, inputs) for method in methods]
    if len(results) == 1: return results[0]
    return {"counts": [row for result in results for row in result["counts"]],
            "issues": [issue for result in results for issue in result["issues"]],
            "excluded_boundaries":[boundary for result in results for boundary in result["excluded_boundaries"]],
            "input_assumptions": list(dict.fromkeys(note for result in results for note in result["input_assumptions"])),
            "coverage": {"status": "separate_method_scopes", "methods": {result["scope"]["entry_method"]: result["coverage"] for result in results},
                         "source_executed": False, "torch_export_used": False, "full_network_guarantee": False},
            "method_results": results}


def analyze_network_forward(model: dict, resolved: dict | None = None, *, load_module=None,
                            max_calls: int = 5000) -> dict:
    """Resolve declared network roots and keep their forward scopes separate."""
    if resolved is None:
        from .network_structure import resolve_network
        resolved = resolve_network(model, load_module=load_module)
    loader = load_module or resolved["load_module"]
    results = [trace_resolved_root(root, loader, model_id=model.get("model_id"), max_calls=max_calls)
               for root in resolved.get("roots", [])]
    return {"model_id": model.get("model_id"), "counts": [row for result in results for row in result["counts"]],
            "issues": list(resolved.get("issues", [])) + [issue for result in results for issue in result["issues"]],
            "scopes": results, "coverage": {"root_count": len(results), "source_executed": False,
                                             "torch_export_used": False, "full_network_guarantee": False}}
