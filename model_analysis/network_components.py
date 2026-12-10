"""Discover independently bound multimodal components from constructor/source evidence.

Names nominate candidates; concrete bindings, configuration identity, method
signatures and actual parent calls establish roles. No reference architecture,
graph or weight file is used. Nested connector boundaries remain explicit.
"""
from __future__ import annotations

import ast
from collections import deque

from .definition_counts import _Instance, _Repeat
from .network_structure import NetworkStructure, SequentialValue, sequence_length


ROLES = ("vision", "connector", "language", "other")
_VISION = {"visual", "vision_tower", "vision_model", "vision_encoder", "image_encoder"}
_LANGUAGE = {"language_model", "text_model", "text_encoder", "llm"}
_CONNECTOR = {"merger", "multi_modal_projector", "mm_projector", "vision_projector", "visual_projector",
              "embed_vision", "mlp1", "resampler", "deepstack_merger_list", "projector"}


def _under(path, parent):
    return path == parent or path.startswith(parent + ".") or path.startswith(parent + "[")


def _methods(tree, instance):
    for owner in tree.mro(instance.name):
        found = tree.resolve_symbol(owner)
        if found and isinstance(found[1], ast.ClassDef):
            for fn in found[1].body:
                if isinstance(fn, ast.FunctionDef):
                    yield found[0], fn


def _evidence(source, node, reason, **fields):
    return {"reason": reason, "module": source["module"], "path": source.get("path"),
            "url": source.get("url"), "source_sha256": source.get("sha256"), "revision": source.get("revision"),
            "line": getattr(node, "lineno", None), **fields}


def _binding(node):
    parent = node.get("parent")
    if not parent or not isinstance(parent["instance"], _Instance):
        return []
    evidence = []
    for source, fn in _methods(node["tree"], parent["instance"]):
        if fn.name != "__init__":
            continue
        for item in ast.walk(fn):
            if not isinstance(item, (ast.Assign, ast.AnnAssign)):
                continue
            for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id == "self" and target.attr == node["member"]):
                    evidence.append(_evidence(source, item, "actual_constructor_member_binding",
                                              member=target.attr, expression=ast.unparse(item.value)[:450]))
    return evidence


def _parent_calls(node):
    parent = node.get("parent")
    if not parent or not isinstance(parent["instance"], _Instance):
        return []
    result = []
    for source, fn in _methods(node["tree"], parent["instance"]):
        if fn.name == "__init__":
            continue
        for call in ast.walk(fn):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if isinstance(func, ast.Subscript):
                func = func.value
            if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and func.value.id == "self" and func.attr == node["member"]):
                result.append(_evidence(source, call, "declared_parent_calls_member", function=fn.name))
    return result


def _forward(node):
    if isinstance(node["instance"], SequentialValue):
        return None
    return node["tree"].resolve_method(node["instance"], "forward")


def _parameters(node):
    resolved = _forward(node)
    return {p.arg for p in [*resolved[1].args.posonlyargs, *resolved[1].args.args, *resolved[1].args.kwonlyargs]
            if p.arg != "self"} if resolved else set()


def _config(node):
    record = node.get("record") or {}
    env = record.get("env") or {}
    config = env.get("config")
    if not isinstance(config, dict):
        config = env.get("self", {}).get("config")
    return config if isinstance(config, dict) else {}


def _collect(original):
    tree = original["structure"]
    queue = deque([(original["instance"], original.get("path") or original.get("component") or "model", None, "", 0)])
    nodes, seen = [], set()
    while queue and len(nodes) < 256:
        instance, path, parent, member, depth = queue.popleft()
        identity = (id(instance), path)
        if identity in seen or depth > 5:
            continue
        seen.add(identity)
        record = tree.instance_records.get(id(instance)) if isinstance(instance, _Instance) else None
        node = {"instance": instance, "path": path, "parent": parent, "member": member,
                "record": record, "tree": tree, "original": original}
        nodes.append(node)
        if not record or instance.name.startswith("torch.nn."):
            continue
        for name, value in record.get("env", {}).get("self", {}).items():
            if name.startswith("_"):
                continue
            child_path = path + "." + name
            if isinstance(value, (_Instance, SequentialValue)):
                queue.append((value, child_path, node, name, depth + 1))
            elif isinstance(value, list) and name in _CONNECTOR:
                offset = 0
                for item in value:
                    count = item.count if isinstance(item, _Repeat) else 1
                    child = item.value if isinstance(item, _Repeat) else item
                    if isinstance(child, (_Instance, SequentialValue)) and count <= 16:
                        # A compressed declaration is represented once until
                        # its parent's actual loop proves a repetition factor.
                        marker = "[*]" if isinstance(item, _Repeat) and count > 1 else ""
                        queue.append((child, f"{child_path}[{offset}]{marker}", node, name, depth + 1))
                    offset += count
    return nodes


def _role_proof(node, role):
    config, params = _config(node), _parameters(node)
    member, original = node["member"], node["original"]
    cfg_parent = _config(node["parent"]) if node.get("parent") else original.get("config") or {}
    key = "vision_config" if role == "vision" else "text_config"
    config_bound = isinstance(config, dict) and bool(config) and config is cfg_parent.get(key)
    if role == "vision":
        input_proof = bool(params & {"pixel_values", "pixel_position_ids", "grid_thw"})
        structure_proof = "patch_size" in config and any(k in config for k in ("image_size", "in_channels", "num_channels", "in_chans", "temporal_patch_size"))
        candidate = member in _VISION or node.get("parent") is None and "input_ids" not in params and not isinstance(config.get("text_config"), dict)
        accepted = candidate and (input_proof or config_bound and structure_proof)
    else:
        input_proof = "input_ids" in params
        structure_proof = "vocab_size" in config and any(k in config for k in ("num_hidden_layers", "n_layer", "num_layers"))
        candidate = member in _LANGUAGE or node.get("parent") is None and not any(isinstance(config.get(k), dict) for k in ("vision_config", "audio_config"))
        accepted = candidate and (input_proof or config_bound and structure_proof)
    if not accepted or not _forward(node):
        return []
    source, fn, _ = _forward(node)
    return _binding(node) + [_evidence(source, fn, "concrete_modality_entry", role=role,
                    matching_inputs=sorted(params & ({"pixel_values", "pixel_position_ids", "grid_thw"} if role == "vision" else {"input_ids"})),
                    config_subobject_identity=config_bound, config_model_type=config.get("model_type"))]


def _bridge_flow(node, vision_nodes):
    parent = node.get("parent")
    if not parent or not isinstance(parent["instance"], _Instance):
        return []
    vision_members = {v["member"] for v in vision_nodes if v.get("parent") is parent}
    result = []
    for source, fn in _methods(node["tree"], parent["instance"]):
        if fn.name == "__init__": continue
        tainted = set()
        def vision_value(expr):
            for item in ast.walk(expr):
                if isinstance(item, ast.Name) and item.id in tainted: return True
                if (isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
                        and isinstance(item.func.value, ast.Name) and item.func.value.id == "self"
                        and item.func.attr in vision_members): return True
            return False
        for statement in ast.walk(fn):
            if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None and vision_value(statement.value):
                for target in statement.targets if isinstance(statement, ast.Assign) else [statement.target]:
                    if isinstance(target, ast.Name): tainted.add(target.id)
            if (isinstance(statement, ast.Call) and isinstance(statement.func, ast.Attribute)
                    and isinstance(statement.func.value, ast.Name) and statement.func.value.id == "self"
                    and statement.func.attr == node["member"]
                    and any(vision_value(arg) for arg in [*statement.args, *(kw.value for kw in statement.keywords)])):
                result.append(_evidence(source, statement, "vision_output_passed_to_connector", function=fn.name))
    return result


def _output_widths(node):
    """Read concrete Linear output widths, without treating names as roles."""
    values, seen, widths = [node["instance"]], set(), set()
    while values and len(seen) < 64:
        value = values.pop()
        if id(value) in seen: continue
        seen.add(id(value))
        if isinstance(value, list):
            values.extend(value)
        elif isinstance(value, _Instance):
            record = node["tree"].instance_records.get(id(value))
            members = (record or {}).get("env", {}).get("self", {})
            width = members.get("out_features")
            if value.name.startswith("torch.nn.") and value.name.endswith(".Linear") and isinstance(width, int):
                widths.add(width)
            values.extend(child for child in members.values() if isinstance(child, (_Instance, list)))
    return widths


def _clip_dual_encoder(original):
    instance, tree = original["instance"], original["structure"]
    if not isinstance(instance, _Instance) or instance.name != "transformers.models.clip.modeling_clip.CLIPModel":
        return []
    calls, forward = set(), None
    for source, fn in _methods(tree, instance):
        if fn.name == "forward": forward = (source, fn)
        if fn.name not in {"forward", "get_image_features", "get_text_features"}: continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
    if forward and {"visual_projection", "text_projection", "matmul"} <= calls:
        return [_evidence(forward[0], forward[1], "declared_dual_encoder_contrastive_outputs",
                          note="Image and text projections feed the contrastive similarity; no vision-to-language connector is declared by this source architecture.")]
    return []


def _declared_modalities(original):
    tree, instance = original["structure"], original["instance"]
    if not isinstance(instance, _Instance): return None
    for owner in tree.mro(instance.name):
        found = tree.resolve_symbol(owner)
        if not found or not isinstance(found[1], ast.ClassDef): continue
        for node in found[1].body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "input_modalities" for t in node.targets):
                try: value = ast.literal_eval(node.value)
                except (ValueError, TypeError): return None
                if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
                    return set(value), _evidence(found[0], node, "declared_input_modalities", modalities=list(value))
                return None
    return None


def _repeat_proof(node):
    """Prove indexed connector use for distinct selected encoder layers."""
    parent = node.get("parent")
    members = (parent or {}).get("record", {}).get("env", {}).get("self", {})
    container = members.get(node["member"])
    record = node.get("record") or {}
    if not parent or not isinstance(container, list): return None
    repeat_count = record.get("multiplier")
    if not isinstance(repeat_count, int) or repeat_count <= 1 or sequence_length(container) != repeat_count:
        return None
    def member_name(expr):
        return expr.attr if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self" else None
    for source, fn in _methods(node["tree"], parent["instance"]):
        if fn.name != "forward": continue
        for loop in fn.body:
            if not (isinstance(loop, ast.For) and isinstance(loop.target, (ast.Tuple, ast.List)) and len(loop.target.elts) == 2
                    and isinstance(loop.target.elts[0], ast.Name) and isinstance(loop.iter, ast.Call)
                    and isinstance(loop.iter.func, ast.Name) and loop.iter.func.id == "enumerate"
                    and len(loop.iter.args) == 1 and not loop.iter.keywords):
                continue
            blocks = members.get(member_name(loop.iter.args[0]))
            if not isinstance(blocks, list) or any(isinstance(n, (ast.Break, ast.Continue, ast.Return, ast.Raise)) for n in ast.walk(loop)):
                continue
            layer_name, block_count = loop.target.elts[0].id, sequence_length(blocks)
            for guard in loop.body:
                if not (isinstance(guard, ast.If) and isinstance(guard.test, ast.Compare)
                        and isinstance(guard.test.left, ast.Name) and guard.test.left.id == layer_name
                        and len(guard.test.ops) == 1 and isinstance(guard.test.ops[0], ast.In)):
                    continue
                index_name = member_name(guard.test.comparators[0])
                indices = members.get(index_name)
                if not (isinstance(indices, (list, tuple)) and len(indices) == repeat_count
                        and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < block_count for i in indices)
                        and len(set(indices)) == len(indices)):
                    continue
                for statement in guard.body:
                    if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)):
                        continue
                    call = statement.value
                    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript)
                            and member_name(call.func.value) == node["member"]):
                        continue
                    index = call.func.slice
                    if (isinstance(index, ast.Call) and isinstance(index.func, ast.Attribute) and index.func.attr == "index"
                            and member_name(index.func.value) == index_name and len(index.args) == 1 and not index.keywords
                            and isinstance(index.args[0], ast.Name) and index.args[0].id == layer_name):
                        return repeat_count, _evidence(source, call, "verified_indexed_connector_loop",
                            component_multiplier=repeat_count, layer_indices=list(indices), declared_block_count=block_count,
                            loop_line=loop.lineno, guard_line=guard.lineno)
    return None


def _input_bindings(node, role, part):
    params = _parameters(node)
    tensor = {"kind": "tensor", "presence": True}
    result = {}
    if role == "language" and part == "language_core":
        if "input_ids" in params: result["input_ids"] = dict(tensor)
        if "inputs_embeds" in params: result["inputs_embeds"] = None
    elif role == "vision" and part == "vision_encoder":
        for name in ("pixel_values", "hidden_states", "grid_thw", "pixel_position_ids"):
            if name in params: result[name] = dict(tensor)
    elif role == "other" and part == "audio_encoder":
        for name in ("input_features", "input_values", "audio_values", "attention_mask", "input_features_mask"):
            if name in params: result[name] = dict(tensor)
    else:
        resolved = _forward(node)
        positional = [p.arg for p in [*resolved[1].args.posonlyargs, *resolved[1].args.args] if p.arg != "self"] if resolved else ["hidden_states"]
        if positional: result[positional[0]] = dict(tensor)
    return result


def _root(node, role, part, proof):
    original, instance = node["original"], node["instance"]
    record = node.get("record") or {}
    source = record.get("source") or {}
    root = {**original, "instance": instance, "structure": node["tree"], "component": node["path"],
            "path": node["path"], "instance_path": node["path"], "component_role": role,
            "scope": part, "partition_scope": part, "analysis_role": "component",
            "module": source.get("module", original.get("module")),
            "class_name": instance.name.rsplit(".", 1)[-1] if isinstance(instance, _Instance) else "Sequential",
            "entry_methods": ["forward"], "binding_evidence": proof,
            "input_bindings": _input_bindings(node, role, part), "scope_partial": False,
            "exclude_instance_ids": [], "exclude_instance_paths": []}
    if "[*]" in node["path"]:
        proven = _repeat_proof(node)
        if proven:
            root["component_multiplier"] = proven[0]
            root["binding_evidence"] = [*proof, proven[1]]
        else:
            root["scope_partial"] = True
            root["binding_evidence"] = [*proof, {"reason": "repeated_component_representative_only",
                                              "declared_multiplier": record.get("multiplier"),
                                              "note": "Forward loop multiplicity is not yet proven; no factor applied."}]
    return root


def discover_components(model, resolved_network):
    roots, assignments, issues = [], [], []
    statuses = {role: {"status": "unknown", "reason": "No independently proven component binding", "expected": None} for role in ROLES}
    for original in resolved_network.get("roots", []):
        if "reference" in str(original.get("implementation_scope", "")):
            continue
        nodes = _collect(original)
        vision, language = [], []
        for role, destination in (("vision", vision), ("language", language)):
            for node in nodes:
                proof = _role_proof(node, role)
                if proof and not any(_under(node["path"], earlier["path"]) for earlier, _ in destination):
                    destination.append((node, proof))
        vision_nodes = [node for node, _ in vision]
        language_nodes = [node for node, _ in language]
        language_widths = {cfg[key] for n in language_nodes for cfg in
                           (_config(n), original.get("config") or {}, (original.get("config") or {}).get("text_config") or {})
                           for key in ("hidden_size", "width", "d_model") if isinstance(cfg, dict) and isinstance(cfg.get(key), int)}
        connectors = []
        for node in nodes:
            if node["member"] not in _CONNECTOR or not (_forward(node) or isinstance(node["instance"], SequentialValue)):
                continue
            calls = _parent_calls(node)
            nested = next((v for v in vision_nodes if node["path"] != v["path"] and _under(node["path"], v["path"])), None)
            flow = _bridge_flow(node, vision_nodes)
            # A nested member must be called by the proven visual network.
            # Its concrete constructor binding is retained as a separate scope.
            if calls and nested and bool(_output_widths(node) & language_widths) or flow:
                proof = _binding(node) + calls + flow
                if nested:
                    proof.append({"reason": "connector_bound_inside_visual_network", "vision_instance_path": nested["path"], "instance_path": node["path"]})
                connectors.append((node, proof))
        selected = []
        for node, proof in vision:
            root = _root(node, "vision", "vision_encoder", proof)
            nested = [child for child, _ in connectors if _under(child["path"], node["path"])]
            root["exclude_instance_ids"] = sorted({id(child["instance"]) for child in nested})
            root["exclude_instance_paths"] = [child["path"] for child in nested]
            root["excluded_component_paths"] = root["exclude_instance_paths"]
            selected.append(root)
        for node, proof in connectors:
            connector = _root(node, "connector", "visual_to_language_connector", proof)
            selected.append(connector)
            if "[*]" in node["path"] and not connector.get("component_multiplier"):
                issues.append({"reason": "repeated_connector_multiplicity_unresolved", "instance_path": node["path"],
                               "note": "Only a representative entry is counted until the parent loop factor is verified."})
        for node, proof in language:
            selected.append(_root(node, "language", "language_core", proof))
        # The language core usually returns hidden states; its actual caller's
        # lm_head is a disjoint component and must not disappear from totals.
        for node in nodes:
            if node["member"] not in {"lm_head", "embed_out"} or not language_nodes or not _forward(node):
                continue
            if any(_under(node["path"], core["path"]) for core in language_nodes):
                continue
            calls = _parent_calls(node)
            if calls:
                selected.append(_root(node, "language", "language_output_head", _binding(node) + calls))
        audio_nodes = []
        for node in nodes:
            if node["member"] not in {"audio_tower", "audio_encoder", "audio_model"}:
                continue
            params, calls = _parameters(node), _parent_calls(node)
            if calls and params & {"input_features", "input_values", "audio_values"}:
                source, fn, _ = _forward(node)
                proof = _binding(node) + calls + [_evidence(source, fn, "concrete_audio_entry", matching_inputs=sorted(params & {"input_features", "input_values", "audio_values"}))]
                selected.append(_root(node, "other", "audio_encoder", proof))
                audio_nodes.append(node)
        audio_connectors = []
        for node in nodes:
            if node["member"] not in {"embed_audio", "audio_projector", "audio_connector"} or not _forward(node):
                continue
            flow = _bridge_flow(node, audio_nodes)
            if flow:
                flow = [{**proof, "reason": "audio_output_passed_to_connector"} for proof in flow]
                selected.append(_root(node, "other", "audio_to_language_connector", _binding(node) + _parent_calls(node) + flow))
                audio_connectors.append(node)
        for audio in selected:
            if audio.get("partition_scope") != "audio_encoder": continue
            nested = [node for node in audio_connectors if _under(node["path"], audio["instance_path"])]
            audio["exclude_instance_ids"] = sorted({id(node["instance"]) for node in nested})
            audio["exclude_instance_paths"] = [node["path"] for node in nested]
        dual_encoder = _clip_dual_encoder(original) if vision and language else []
        if dual_encoder:
            for node in nodes:
                role = {"visual_projection": "vision", "text_projection": "language"}.get(node["member"])
                calls = _parent_calls(node) if role else []
                if role and calls and _forward(node):
                    selected.append(_root(node, role, role + "_output_projection", _binding(node) + calls + dual_encoder))
            statuses["connector"] = {"status": "absent", "expected": False,
                                      "reason": "Source declares separate image/text projections and contrastive similarity, not a vision-to-language connector",
                                      "evidence": dual_encoder}
        declared_modalities = _declared_modalities(original)
        if declared_modalities and not any(isinstance((original.get("config") or {}).get(key), dict) for key in ("vision_config", "text_config", "audio_config")):
            modalities, evidence = declared_modalities
            if modalities <= {"image", "video"} and vision and not language and any(n["instance"] is original["instance"] for n in vision_nodes):
                for role in ("language", "connector"):
                    statuses[role] = {"status": "absent", "expected": False, "reason": "The declared standalone network accepts only visual modalities", "evidence": [evidence]}
            elif modalities == {"text"} and language and not vision and any(n["instance"] is original["instance"] for n in language_nodes):
                for role in ("vision", "connector"):
                    statuses[role] = {"status": "absent", "expected": False, "reason": "The declared standalone network accepts only text", "evidence": [evidence]}
        if not selected:
            # Preserve other explicitly declared networks (UNet/VAE/3D/etc.)
            # with their existing method scopes, without relabelling as vision.
            selected.append({**original, "component_role": "other", "instance_path": original.get("path"),
                             "scope_partial": True, "binding_evidence": [{"reason": "declared_network_without_proven_modality_partition"}]})
        elif vision and language and not any(root["instance"] is original["instance"] for root in selected):
            wrapper = original["structure"].resolve_method(original["instance"], "forward")
            issues.append({"reason": "multimodal_wrapper_fusion_not_counted", "instance_path": original.get("path"),
                           "note": "Selected component entries are disjoint; caller-level image/token packing, fusion and optional modality paths are not yet independently expanded.",
                           "evidence": [_evidence(wrapper[0], wrapper[1], "unexpanded_multimodal_wrapper")] if wrapper else []})
            statuses["other"].update(expected=True, reason="Caller-level multimodal fusion and optional modalities remain outside the independently counted component entries")
        selected_paths = {root.get("instance_path") for root in selected}
        residual = [node for node in nodes if node["member"] in {"audio_tower", "audio_encoder", "audio_model", "embed_audio", "audio_projector", "audio_connector"}
                    and node["path"] not in selected_paths]
        if residual:
            issues.append({"reason": "additional_modality_components_not_partitioned", "instance_paths": [node["path"] for node in residual],
                           "note": "Bound audio/other modality members remain outside vision/connector/language component totals."})
            statuses["other"].update(expected=True, reason="Additional bound audio/other modality components are listed as uncovered scopes")
        for root in selected:
            key = (root["component_role"], root["instance_path"], tuple(root.get("entry_methods", [])))
            if any((r["component_role"], r["instance_path"], tuple(r.get("entry_methods", []))) == key for r in roots):
                continue
            roots.append(root)
            assignments.append({"role": root["component_role"], "instance_path": root["instance_path"],
                                "scope": root.get("partition_scope") or root.get("scope"), "status": "bound",
                                "evidence": root.get("binding_evidence", []),
                                "excluded_component_paths": root.get("exclude_instance_paths", [])})
    for role in ROLES:
        matches = [assignment for assignment in assignments if assignment["role"] == role]
        if matches:
            statuses[role] = {"status": "bound", "reason": "Concrete component bindings and source entry points are listed; runtime coverage is assessed separately",
                              "expected": True, "instance_paths": [item["instance_path"] for item in matches]}
            if role == "other" and any(issue.get("reason") == "multimodal_wrapper_fusion_not_counted" for issue in issues):
                statuses[role].update(status="partial", reason="Explicit independent audio/other components are counted; caller-level multimodal fusion remains outside those disjoint scopes")
    config = model.get("configs", {}).get("config.json") or {}
    for role, key in (("vision", "vision_config"), ("language", "text_config")):
        if statuses[role]["status"] == "unknown" and isinstance(config.get(key), dict):
            statuses[role].update(expected=True, reason="Configuration declares this modality, but its concrete bound entry is unresolved")
    return {"model_id": model["model_id"], "roots": roots, "assignments": assignments,
            "status": statuses, "issues": issues, "code_executed": False, "weights_loaded": False}
