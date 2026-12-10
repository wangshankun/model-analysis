"""Shared source-only constructor values and bounded AST expression interpreter.

These bindings support network structure resolution. They do not publish an
operator inventory, template estimate, graph or allocation-count report.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import warnings


_UNKNOWN = object()
_MAX_REPEAT = 100_000


@dataclass
class _Instance:
    name: str
    args: list
    kwargs: dict


@dataclass
class _Repeat:
    value: object
    count: int


@lru_cache(maxsize=192)
def _parse(module, text, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(text)
    classes, aliases = {}, {}
    package = module.split(".") if str(path or "").endswith("__init__.py") else module.split(".")[:-1]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(package[:len(package)-node.level+1] + ([node.module] if node.module else [])) if node.level else node.module or ""
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = ".".join(filter(None, [base, alias.name]))
    return classes, aliases, hashlib.sha256(text.encode()).hexdigest()


class _Definitions:
    """Small abstract interpreter for constructors; never evaluates Python code."""
    def __init__(self, loader, limit=300):
        self.loader, self.limit = loader, limit
        self.modules = {}
        self.active = set()
        self.visits = 0
        self.gaps = set()
        self.allocated = {}

    def load(self, module):
        if module in self.modules:
            return self.modules[module]
        self.modules[module] = None
        try:
            raw = self.loader(module)
            if not raw:
                return None
            get = raw.get if isinstance(raw, dict) else lambda k, d=None: getattr(raw, k, d)
            text, path = get("text", ""), get("path")
            classes, aliases, sha = _parse(module, text, path)
            result = {"module": module, "classes": classes, "aliases": aliases,
                      "path": path, "url": get("url"), "sha256": sha,
                      "revision": get("revision"), "lines": text.splitlines()}
            self.modules[module] = result
            return result
        except (OSError, ValueError, SyntaxError, TypeError):
            self.gaps.add("source_unavailable_or_unparseable:" + module)
            return None

    def symbol(self, node, source):
        if isinstance(node, ast.Name):
            return source["aliases"].get(node.id, source["module"] + "." + node.id)
        if isinstance(node, ast.Attribute):
            root = self.symbol(node.value, source)
            return root + "." + node.attr if root else None
        return None

    def evaluate(self, node, env, source):
        if node is None:
            return _UNKNOWN
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Attribute):
            parent = self.evaluate(node.value, env, source)
            return parent.get(node.attr, _UNKNOWN) if isinstance(parent, dict) else _UNKNOWN
        if isinstance(node, ast.Subscript):
            parent, key = self.evaluate(node.value, env, source), self.evaluate(node.slice, env, source)
            try:
                return parent[key] if isinstance(parent, (dict, list, tuple)) and key is not _UNKNOWN else _UNKNOWN
            except (KeyError, IndexError, TypeError):
                return _UNKNOWN
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.evaluate(x, env, source) for x in node.elts]
        if isinstance(node, ast.Dict):
            return {self.evaluate(k, env, source): self.evaluate(v, env, source) for k, v in zip(node.keys, node.values) if k is not None}
        if isinstance(node, ast.IfExp):
            condition = self.evaluate(node.test, env, source)
            return self.evaluate(node.body if condition else node.orelse, env, source) if isinstance(condition, (bool, int, str, type(None))) else _UNKNOWN
        if isinstance(node, ast.UnaryOp):
            value = self.evaluate(node.operand, env, source)
            if value is _UNKNOWN:
                return _UNKNOWN
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub) and isinstance(value, (int, float)):
                return -value
        if isinstance(node, ast.BinOp):
            left, right = self.evaluate(node.left, env, source), self.evaluate(node.right, env, source)
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                if isinstance(node.op, ast.Add): return left + right
                if isinstance(node.op, ast.Sub): return left - right
                if isinstance(node.op, ast.Mult): return left * right
                if isinstance(node.op, ast.FloorDiv) and right: return left // right
            if isinstance(node.op, ast.Mult) and isinstance(left, list) and isinstance(right, int) and 0 <= right <= _MAX_REPEAT:
                # Python list multiplication aliases the same objects; it does
                # not allocate a new layer for every list slot.
                return left * right
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = self.evaluate(node.left, env, source), self.evaluate(node.comparators[0], env, source)
            if left is not _UNKNOWN and right is not _UNKNOWN:
                try:
                    op = node.ops[0]
                    if isinstance(op, (ast.Eq, ast.Is)): return left == right
                    if isinstance(op, (ast.NotEq, ast.IsNot)): return left != right
                    if isinstance(op, ast.Gt): return left > right
                    if isinstance(op, ast.GtE): return left >= right
                    if isinstance(op, ast.Lt): return left < right
                    if isinstance(op, ast.LtE): return left <= right
                    if isinstance(op, ast.In): return left in right
                    if isinstance(op, ast.NotIn): return left not in right
                except TypeError:
                    return _UNKNOWN
        if isinstance(node, ast.BoolOp):
            values = [self.evaluate(value, env, source) for value in node.values]
            if any(value is _UNKNOWN for value in values): return _UNKNOWN
            if isinstance(node.op, ast.And): return all(values)
            if isinstance(node.op, ast.Or): return any(values)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)) and len(node.generators) == 1:
            generator = node.generators[0]
            iterator = self.evaluate(generator.iter, env, source)
            if isinstance(iterator, range) and not generator.ifs and 0 <= len(iterator) <= _MAX_REPEAT:
                # Index-dependent constructions cannot be assumed homogeneous.
                names = {n.id for n in ast.walk(generator.target) if isinstance(n, ast.Name)}
                used = {n.id for n in ast.walk(node.elt) if isinstance(n, ast.Name)}
                if names & used:
                    if len(iterator) > 512:
                        return _UNKNOWN
                    result = []
                    for value in iterator:
                        nested = dict(env)
                        if isinstance(generator.target, ast.Name): nested[generator.target.id] = value
                        result.append(self.evaluate(node.elt, nested, source))
                    return result
                return [_Repeat(self.evaluate(node.elt, env, source), len(iterator))]
            return _UNKNOWN
        if isinstance(node, ast.Call):
            args = [self.evaluate(arg, env, source) for arg in node.args]
            kwargs = {kw.arg: self.evaluate(kw.value, env, source) for kw in node.keywords if kw.arg}
            if isinstance(node.func, ast.Name):
                if node.func.id == "range" and all(isinstance(x, int) and not isinstance(x, bool) for x in args):
                    try:
                        result = range(*args)
                        return result if len(result) <= _MAX_REPEAT else _UNKNOWN
                    except (TypeError, ValueError): return _UNKNOWN
                if node.func.id == "getattr" and len(args) >= 2 and isinstance(args[0], dict):
                    return args[0].get(args[1], args[2] if len(args) > 2 else _UNKNOWN)
                if node.func.id == "len" and len(args) == 1 and isinstance(args[0], (list, tuple, dict, str)):
                    return len(args[0])
            name = self.symbol(node.func, source)
            if name in {"torch.nn.ModuleList", "torch.nn.Sequential"}:
                return args[0] if len(args) == 1 and isinstance(args[0], list) else args
            if name == "torch.nn.ModuleDict":
                return args[0] if args and isinstance(args[0], dict) else _UNKNOWN
            if name and name.endswith("._from_config"):
                name = name.rsplit(".", 1)[0]
            return _Instance(name, args, kwargs) if name else _UNKNOWN
        return _UNKNOWN

    def bind(self, target, value, env):
        if isinstance(target, ast.Name): env[target.id] = value
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
            env["self"][target.attr] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, list) and len(target.elts) == len(value):
            for child, item in zip(target.elts, value): self.bind(child, item, env)

    def statements(self, statements, env, source):
        for node in statements:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = self.evaluate(node.value, env, source)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self.bind(target, value, env)
                    if value is _UNKNOWN and isinstance(target, ast.Attribute) and node.value is not None:
                        calls = [child for child in ast.walk(node.value) if isinstance(child, ast.Call)]
                        if any((self.symbol(call.func, source) or "").startswith("torch.nn.") or
                               (isinstance(call.func, ast.Name) and call.func.id in source["classes"]) for call in calls):
                            self.gaps.add(f"unresolved_module_definition:{source['module']}:{node.lineno}:{target.attr}")
            elif isinstance(node, ast.If):
                condition = self.evaluate(node.test, env, source)
                if isinstance(condition, (bool, int, str, type(None))):
                    self.statements(node.body if condition else node.orelse, env, source)
                else:
                    self.gaps.add(f"unresolved_constructor_branch:{source['module']}:{node.lineno}")
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Attribute) and call.func.attr in {"append", "extend"}:
                    target = self.evaluate(call.func.value, env, source)
                    if isinstance(target, list) and call.args:
                        value = self.evaluate(call.args[0], env, source)
                        if call.func.attr == "append": target.append(value)
                        elif isinstance(value, list): target.extend(value)
                elif isinstance(call.func, ast.Attribute) and call.func.attr == "__init__":
                    # Ordinary nn.Module/PreTrainedModel initialization does not
                    # define model layers. Other custom bases remain a gap.
                    pass
            elif isinstance(node, (ast.For, ast.While, ast.Try)):
                self.gaps.add(f"unsupported_constructor_control_flow:{source['module']}:{node.lineno}")

    def expand(self, instance, multiplier=1, member_path="", parent_evidence=None):
        if isinstance(instance, _Repeat):
            return self.expand(instance.value, multiplier * instance.count, member_path + "[*]", parent_evidence)
        if isinstance(instance, list):
            for i, value in enumerate(instance): self.expand(value, multiplier, f"{member_path}[{i}]", parent_evidence)
            return
        if isinstance(instance, dict):
            for key, value in instance.items():
                if isinstance(value, (_Instance, _Repeat, list)):
                    self.expand(value, multiplier, f"{member_path}.{key}", parent_evidence)
            return
        if not isinstance(instance, _Instance):
            return
        if multiplier <= 0 or multiplier > _MAX_REPEAT:
            return
        if id(instance) in self.allocated:
            return
        self.allocated[id(instance)] = instance
        if instance.name.startswith("torch.nn."):
            if instance.name.rsplit(".", 1)[-1] in {"Parameter", "ParameterList", "ParameterDict"}:
                return
            return
        if self.visits >= self.limit or instance.name in self.active:
            self.gaps.add("constructor_recursion_or_budget:" + instance.name)
            return
        module, _, name = instance.name.rpartition(".")
        source = self.load(module)
        cls = source["classes"].get(name) if source else None
        if cls is None:
            self.gaps.add("constructor_unresolved:" + instance.name)
            return
        fn = next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"), None)
        if fn is None:
            self.gaps.add("inherited_constructor_not_expanded:" + instance.name)
            return
        self.active.add(instance.name)
        self.visits += 1
        params = [*fn.args.posonlyargs, *fn.args.args][1:]
        defaults = dict(zip([p.arg for p in params][-len(fn.args.defaults):], fn.args.defaults)) if fn.args.defaults else {}
        env = {"self": {}}
        for i, param in enumerate(params):
            env[param.arg] = instance.kwargs.get(param.arg, instance.args[i] if i < len(instance.args) else self.evaluate(defaults.get(param.arg), env, source))
        for param, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            env[param.arg] = instance.kwargs.get(param.arg, self.evaluate(default, env, source))
        self.statements(fn.body, env, source)
        evidence = {"module": module, "class_name": name, "path": source["path"], "url": source["url"],
                    "source_sha256": source["sha256"], "revision": source["revision"], "line": fn.lineno}
        # Object identity removes shared member aliases; repeated ModuleList
        # declarations from comprehensions are explicitly represented above.
        seen = set()
        for member, value in env["self"].items():
            if isinstance(value, (_Instance, _Repeat, list)):
                if id(value) in seen: continue
                seen.add(id(value))
                self.expand(value, multiplier, f"{member_path}.{member}", evidence)
        self.active.remove(instance.name)
