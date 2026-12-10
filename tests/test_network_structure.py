import ast
from copy import deepcopy
import textwrap
import unittest
from unittest.mock import patch

from model_analysis.definition_counts import _Instance, _Repeat, _UNKNOWN
from model_analysis.network_structure import (BoundMethod, ModuleListValue, NetworkStructure,
                                             PartialCall, SequentialValue, SymbolReference,
                                             prepare_literal_text_config, prepare_qwen2_5_flat_config, resolve_network,
                                             sequence_length, torch_source_loader)
from model_analysis.source_resolver import package_loader


def loader_for(sources):
    def load(module):
        if module.startswith("torch."):
            return torch_source_loader(module)
        if module in sources:
            return {"module": module, "text": textwrap.dedent(sources[module]),
                    "path": module.replace(".", "/") + ".py", "revision": "pinned-fixture"}
        return package_loader(module)
    return load


class NetworkStructureTests(unittest.TestCase):
    def test_literal_text_defaults_are_exact_allowlisted_and_preserve_explicit_values(self):
        for outer, cls, text_type, intermediate in [("llava", "LlavaForConditionalGeneration", "llama", 11008),
                                                   ("llava_next", "LlavaNextModel", "mistral", 14336)]:
            config = {"model_type": outer, "text_config": {"model_type": text_type, "hidden_size": 128,
                                                          "attention_bias": None, "num_attention_heads": 4}}
            original = deepcopy(config)
            result, evidence, gaps = prepare_literal_text_config(config, f"transformers.models.{outer}.modeling_{outer}", cls)
            self.assertEqual(config, original)
            self.assertFalse(gaps)
            self.assertEqual(result["text_config"]["num_hidden_layers"], 32)
            self.assertEqual(result["text_config"]["intermediate_size"], intermediate)
            self.assertEqual(result["text_config"]["hidden_size"], 128)
            self.assertIsNone(result["text_config"]["attention_bias"])
            self.assertNotIn("head_dim", result["text_config"])
            self.assertNotIn("num_key_value_heads", result["text_config"])
            self.assertTrue(all(e["source_sha256"] and e["line"] and e["source_line"] and e["library_version"] for e in evidence))
            self.assertEqual(prepare_literal_text_config(config, "repo.custom", cls), (config, [], []))
        unknown = {"model_type": "llava", "text_config": {"model_type": "qwen2"}}
        self.assertEqual(prepare_literal_text_config(unknown, "transformers.models.llava.modeling_llava", "LlavaModel"), (unknown, [], []))

    def test_literal_text_defaults_are_opt_in_and_require_source_proof(self):
        module = "transformers.models.llava.modeling_llava"
        config = {"model_type": "llava", "text_config": {"model_type": "llama"}}
        model = {"model_id": "fixture/llava", "configs": {"config.json": config}}
        load = loader_for({module: "class LlavaModel:\n def __init__(self, config): self.config=config\n def forward(self,x): return x\n"})
        resolved = {"entries": [{"entry_module": module, "class_name": "LlavaModel", "component": "model",
                                  "config_file": "config.json", "scope": "declared_component", "method_names": ["forward"]}],
                    "issues": [], "load_module": load}
        off = resolve_network(model, resolved=resolved)
        on = resolve_network(model, resolved=resolved, settings={"network_resolve_literal_text_config": True})
        self.assertNotIn("num_hidden_layers", off["roots"][0]["config"]["text_config"])
        self.assertEqual(on["roots"][0]["config"]["text_config"]["num_hidden_layers"], 32)
        self.assertTrue(on["roots"][0]["configuration_evidence"])
        with patch("model_analysis.network_structure._literal_text_config_rule", return_value=None):
            result, evidence, gaps = prepare_literal_text_config(config, module, "LlavaModel")
        self.assertEqual(result, config)
        self.assertFalse(evidence)
        self.assertEqual(gaps, ["installed_literal_text_config_source_rule_not_verified"])

    def test_inherited_forward_and_constructor_follow_actual_import_reexport(self):
        load = loader_for({
            "repo.child": "from .exports import Base\nclass Model(Base):\n    pass\n",
            "repo.exports": "from .base import Base\n",
            "repo.base": """
                from torch import nn
                class Base:
                    def __init__(self, config):
                        self.width = config.width
                        self.proj = nn.Linear(config.width, 3)
                    def forward(self, x):
                        return self.proj(x)
            """})
        tree = NetworkStructure(load)
        model = _Instance("repo.child.Model", [{"width": 7}], {})
        tree.expand(model, member_path="model")
        source, fn, env = tree.resolve_method(model, "forward")
        self.assertEqual(source["module"], "repo.base")
        self.assertEqual(env["self"]["width"], 7)
        self.assertEqual(env["self"]["proj"].name, "torch.nn.modules.linear.Linear")
        linear = tree.context(env["self"]["proj"])
        self.assertEqual(linear["env"]["self"]["in_features"], 7)
        self.assertEqual(linear["env"]["self"]["out_features"], 3)

    def test_super_constructor_preserves_base_members_and_actual_c3(self):
        load = loader_for({"repo.model": """
            from torch import nn
            class Base:
                def __init__(self, config):
                    self.base = nn.Linear(3, 3)
                def forward(self, x): return self.base(x)
            class Middle(Base):
                def __init__(self, config):
                    super().__init__(config)
                    self.middle = nn.Linear(3, 3)
            class Model(Middle):
                def __init__(self, config):
                    super().__init__(config)
                    self.output = nn.Linear(3, 3)
        """})
        tree = NetworkStructure(load)
        instance = _Instance("repo.model.Model", [{}], {})
        tree.expand(instance, member_path="model")
        self.assertEqual(set(tree.context(instance)["env"]["self"]), {"base", "middle", "output"})
        self.assertEqual(tree.mro(instance.name), ["repo.model.Model", "repo.model.Middle", "repo.model.Base"])
        self.assertEqual(tree.resolve_method(instance, "forward")[0]["module"], "repo.model")

    def test_container_kinds_repeat_lengths_config_and_shared_identity(self):
        load = loader_for({"repo.model": """
            from torch import nn
            class Block:
                def __init__(self, config): self.linear = nn.Linear(config.width, config.width)
                def forward(self, x): return self.linear(x)
            class Model:
                def __init__(self, config):
                    self.config = config
                    self.layers = nn.ModuleList([Block(config) for _ in range(config.depth)])
                    shared = nn.Linear(4, 4)
                    self.seq = nn.Sequential(shared, shared)
                    self.length = len(self.layers)
                def forward(self, x): return x
        """})
        tree = NetworkStructure(load)
        root = _Instance("repo.model.Model", [{"width": 4, "depth": 5}], {})
        tree.expand(root, member_path="model")
        env = tree.context(root)["env"]["self"]
        self.assertIsInstance(env["layers"], ModuleListValue)
        self.assertIsInstance(env["layers"][0], _Repeat)
        self.assertEqual(sequence_length(env["layers"]), 5)
        self.assertEqual(env["length"], 5)
        self.assertIsInstance(env["seq"], SequentialValue)
        self.assertIs(env["seq"][0], env["seq"][1])
        self.assertEqual(tree.context(env["layers"][0].value)["env"]["config"]["width"], 4)

    def test_constant_loop_tuple_bindings_and_local_factory_select_exact_classes(self):
        load = loader_for({"repo.model": """
            from torch import nn
            def make(kind, width):
                if kind == 'linear': return nn.Linear(width, width)
                if kind == 'relu': return nn.ReLU()
            class Model:
                def __init__(self, config):
                    self.layers = nn.ModuleList([])
                    for index, kind in enumerate(config.kinds):
                        self.layers.append(make(kind, config.width))
                def forward(self, x): return x
        """})
        tree = NetworkStructure(load)
        instance = _Instance("repo.model.Model", [{"kinds": ["linear", "relu"], "width": 8}], {})
        tree.expand(instance)
        layers = tree.context(instance)["env"]["self"]["layers"]
        self.assertEqual([x.name.rsplit(".", 1)[-1] for x in layers], ["Linear", "ReLU"])

    def test_dynamic_constructor_branch_remains_unknown_and_visible(self):
        load = loader_for({"repo.model": """
            from torch import nn
            class Model:
                def __init__(self, config):
                    if config.unknown:
                        self.optional = nn.Linear(4,4)
                    self.kept = nn.Linear(4,4)
                def forward(self, x): return self.kept(x)
        """})
        tree = NetworkStructure(load)
        instance = _Instance("repo.model.Model", [{}], {})
        tree.expand(instance)
        self.assertNotIn("optional", tree.context(instance)["env"]["self"])
        self.assertTrue(any("unresolved_constructor_branch" in gap for gap in tree.gaps))

    def test_installed_activation_mapping_and_partial_are_not_executed(self):
        if not package_loader("transformers.activations"):
            self.skipTest("installed Transformers unavailable")
        load = loader_for({"repo.model": """
            from transformers.activations import ACT2FN
            class Model:
                def __init__(self, config): self.activation = ACT2FN[config.hidden_act]
                def forward(self, x): return self.activation(x)
        """})
        for activation in ("gelu", "gelu_pytorch_tanh"):
            with self.subTest(activation=activation):
                tree = NetworkStructure(load)
                instance = _Instance("repo.model.Model", [{"hidden_act": activation}], {})
                tree.expand(instance)
                child = tree.context(instance)["env"]["self"]["activation"]
                binding = tree.context(child)["env"]["self"]["act"]
                if activation == "gelu":
                    self.assertEqual(binding, SymbolReference("torch.nn.functional.gelu"))
                else:
                    self.assertIsInstance(binding, PartialCall)
                    self.assertEqual(binding.function, SymbolReference("torch.nn.functional.gelu"))
                    self.assertEqual(binding.kwargs, {"approximate": "tanh"})

    def test_source_only_torch_loader_and_lazy_context(self):
        self.assertIsNone(torch_source_loader("torch...os"))
        source = torch_source_loader("torch.nn.modules.linear")
        self.assertIn("class Linear", source["text"])
        tree = NetworkStructure(loader_for({}))
        instance = _Instance("torch.nn.Linear", [7, 3], {"bias": False})
        record = tree.context(instance)
        self.assertEqual(record["env"]["self"]["in_features"], 7)
        self.assertIsNone(record["env"]["self"]["bias"])
        self.assertEqual(record["env"]["self"]["weight"]["shape"], (3, 7))
        self.assertEqual(tree.resolve_method(instance, "forward")[1].name, "forward")

    def test_selected_component_roots_and_separate_vae_methods_exclude_references(self):
        text = """
            class VAE:
                def __init__(self, config): self.config=config
                def forward(self, x): return self.decode(self.encode(x))
                def encode(self, x): return x
                def decode(self, x): return x
            class Model(VAE): pass
        """
        load = loader_for({"repo.model": text})
        model = {"model_id": "repo/model", "configs": {"vae/config.json": {"width": 8}, "model/config.json": {"width": 8}}}
        entries = [{"entry_module": "repo.model", "class_name": "VAE", "component": "vae", "config_file": "vae/config.json",
                    "scope": "declared_component", "method_names": ["forward"]},
                   {"entry_module": "repo.model", "class_name": "Model", "component": "model", "config_file": "model/config.json",
                    "scope": "reference_component", "method_names": ["forward"]}]
        original = deepcopy(model)
        result = resolve_network(model, resolved={"entries": entries, "issues": [], "load_module": load})
        self.assertEqual([r["path"] for r in result["roots"]], ["vae.encode", "vae.decode"])
        self.assertEqual(model, original)
        self.assertTrue(any(r["reason"] == "reference_implementation_excluded" for r in result["issues"]))
        self.assertFalse(result["code_executed"])

    def test_same_named_classes_in_distinct_modules_are_not_merged(self):
        load = loader_for({"repo.a": "class Same:\n def __init__(self): self.value=1\n def forward(self,x): return x\n",
                           "repo.b": "class Same:\n def __init__(self): self.value=2\n def forward(self,x): return x\n"})
        tree = NetworkStructure(load)
        a, b = _Instance("repo.a.Same", [], {}), _Instance("repo.b.Same", [], {})
        self.assertEqual(tree.context(a)["env"]["self"]["value"], 1)
        self.assertEqual(tree.context(b)["env"]["self"]["value"], 2)

    def test_missing_earlier_base_cannot_be_skipped_to_choose_other_forward(self):
        load = loader_for({"repo.model": """
            from missing.base import Unavailable
            class Other:
                def forward(self,x): return x
            class Model(Unavailable, Other):
                def __init__(self): pass
        """})
        tree = NetworkStructure(load)
        instance = _Instance("repo.model.Model", [], {})
        tree.expand(instance)
        self.assertIsNone(tree.resolve_method(instance, "forward"))
        self.assertTrue(any("method_resolution_unavailable_base" in gap for gap in tree.gaps))

    def test_literal_tensor_data_values_are_not_mistaken_for_dimensions(self):
        load = loader_for({"repo.model": """
            import torch
            class Model:
                def __init__(self): self.indices = torch.tensor([3,7])
                def forward(self,x): return x
        """})
        tree = NetworkStructure(load)
        instance = _Instance("repo.model.Model", [], {})
        self.assertEqual(tree.context(instance)["env"]["self"]["indices"]["shape"], (2,))

    def test_qwen2_5_flat_config_uses_verified_defaults_and_layer_schedule(self):
        module = "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl"
        config = {"model_type": "qwen2_5_vl", "num_hidden_layers": 4, "num_attention_heads": 2,
                  "hidden_size": 16, "num_key_value_heads": None, "use_sliding_window": True,
                  "sliding_window": 64, "max_window_layers": 2, "vision_config": {"depth": 1, "hidden_size": 8}}
        original = deepcopy(config)
        result, evidence, gaps = prepare_qwen2_5_flat_config(config, module, "Qwen2_5_VLForConditionalGeneration")
        self.assertFalse(gaps)
        self.assertEqual(config, original)
        self.assertEqual(result["text_config"]["model_type"], "qwen2_5_vl_text")
        self.assertEqual(result["text_config"]["num_key_value_heads"], 2)
        self.assertEqual(result["text_config"]["layer_types"], ["full_attention", "full_attention", "sliding_attention", "sliding_attention"])
        self.assertEqual(result["vision_config"]["model_type"], "qwen2_5_vl_vision")
        self.assertEqual(result["vision_config"]["hidden_size"], 8)
        self.assertEqual(evidence[0]["text_layers"], 4)
        self.assertTrue(evidence[0]["source_sha256"])

    def test_qwen2_5_existing_nested_config_and_other_architectures_are_preserved(self):
        module = "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl"
        config = {"model_type": "qwen2_5_vl", "num_hidden_layers": 99,
                  "text_config": {"num_hidden_layers": 2, "layer_types": ["custom", "custom"]}}
        self.assertEqual(prepare_qwen2_5_flat_config(config, module, "Qwen2_5_VLForConditionalGeneration"), (config, [], []))
        flat = {"model_type": "qwen2_5_vl", "num_hidden_layers": 99}
        self.assertEqual(prepare_qwen2_5_flat_config(flat, "repo.custom", "Qwen2_5_VLForConditionalGeneration"), (flat, [], []))

    def test_qwen2_5_source_rule_must_be_verified_before_adaptation(self):
        config = {"model_type": "qwen2_5_vl", "num_hidden_layers": 4}
        with patch("model_analysis.network_structure._qwen2_5_flat_config_rule", return_value=None):
            result, evidence, gaps = prepare_qwen2_5_flat_config(config, "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl", "Qwen2_5_VLModel")
        self.assertEqual(result, config)
        self.assertFalse(evidence)
        self.assertEqual(gaps, ["qwen2_5_flat_config_source_rule_not_verified"])


if __name__ == "__main__":
    unittest.main()
