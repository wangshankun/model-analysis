"""Disjoint component scopes come from concrete bindings, not model names."""
import textwrap

import pytest

from model_analysis.definition_counts import _Instance
from model_analysis.network_components import discover_components
from model_analysis.network_structure import NetworkStructure, torch_source_loader


SOURCE = """
from torch import nn
class Connector:
    def __init__(self, config): self.proj = nn.Linear(config.width, config.width)
    def forward(self, hidden_states): return self.proj(hidden_states)
class Vision:
    def __init__(self, config):
        self.config = config
        self.patch = nn.Conv2d(3, config.width, 1)
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(config.depth)])
        self.merger = Connector(config)
        self.deepstack_visual_indexes = config.indices
        self.deepstack_merger_list = nn.ModuleList([Connector(config) for _ in range(len(config.indices))])
    def forward(self, pixel_values):
        hidden_states = self.patch(pixel_values)
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states)
            if layer_num in self.deepstack_visual_indexes:
                item = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](hidden_states)
        return self.merger(hidden_states)
class Language:
    def __init__(self, config):
        self.config = config
        self.proj = nn.Linear(config.width, config.width)
    def forward(self, input_ids=None, inputs_embeds=None): return self.proj(inputs_embeds)
class Audio:
    def __init__(self, config): self.proj=nn.Linear(config.width, config.width)
    def forward(self, input_features): return self.proj(input_features)
class Model:
    def __init__(self, config):
        self.config = config
        self.visual = Vision(config.vision_config)
        self.language_model = Language(config.text_config)
        self.lm_head = nn.Linear(config.text_config.width, 32)
        self.audio_tower = Audio(config.audio_config)
        self.embed_audio = Connector(config.text_config)
    def get_audio_features(self, input_features):
        audio_outputs = self.audio_tower(input_features)
        return self.embed_audio(audio_outputs)
    def forward(self, input_ids, pixel_values=None):
        if pixel_values is not None:
            vision_outputs = self.visual(pixel_values)
        return self.lm_head(self.language_model(input_ids=input_ids))
"""


def discover(source=SOURCE, indices=(1, 3, 5)):
    module = "repo.parts"
    def loader(name):
        if name.startswith("torch."): return torch_source_loader(name)
        if name == module:
            return {"module": module, "text": textwrap.dedent(source), "path": "parts.py", "revision": "fixed"}
    config = {"vision_config": {"width": 8, "depth": 6, "indices": list(indices)},
              "text_config": {"width": 8}, "audio_config": {"width": 8}}
    model = {"model_id": "test/model", "configs": {"config.json": config}}
    tree = NetworkStructure(loader)
    instance = _Instance(module + ".Model", [config], {})
    tree.expand(instance, member_path="model")
    root = {"instance": instance, "structure": tree, "path": "model", "component": "model",
            "config_file": "config.json", "config": config, "module": module, "class_name": "Model",
            "entry_methods": ["forward"], "implementation_scope": "declared_repository"}
    return discover_components(model, {"model_id": model["model_id"], "roots": [root], "structure": tree, "load_module": loader})


def test_multimodal_wrapper_is_not_vision_and_nested_connector_is_excluded():
    result = discover()
    vision = [r for r in result["roots"] if r["component_role"] == "vision"]
    assert [r["instance_path"] for r in vision] == ["model.visual"]
    connectors = [r for r in result["roots"] if r["component_role"] == "connector"]
    assert {id(r["instance"]) for r in connectors} <= set(vision[0]["exclude_instance_ids"])
    assert {r["partition_scope"] for r in result["roots"] if r["component_role"] == "language"} == {"language_core", "language_output_head"}
    assert all(r["instance_path"] != "model" for r in result["roots"])
    assert any(i["reason"] == "multimodal_wrapper_fusion_not_counted" for i in result["issues"])


def test_repeated_connector_multiplier_requires_exact_declared_loop_proof():
    result = discover()
    repeated = next(r for r in result["roots"] if "[*]" in r["instance_path"])
    assert repeated["component_multiplier"] == 3
    assert not repeated["scope_partial"]
    proof = next(e for e in repeated["binding_evidence"] if e["reason"] == "verified_indexed_connector_loop")
    assert proof["layer_indices"] == [1, 3, 5]
    assert proof["declared_block_count"] == 6


def test_duplicate_or_out_of_range_indices_never_get_multiplier():
    for indices in ((1, 1, 3), (1, 3, 8)):
        result = discover(indices=indices)
        repeated = next(r for r in result["roots"] if "[*]" in r["instance_path"])
        assert "component_multiplier" not in repeated
        assert repeated["scope_partial"]
        assert any(i["reason"] == "repeated_connector_multiplicity_unresolved" for i in result["issues"])


def test_fixed_index_call_is_only_a_representative_not_repeat_count():
    source = SOURCE.replace("self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)]", "self.deepstack_merger_list[0]")
    result = discover(source)
    repeated = next(r for r in result["roots"] if "[*]" in r["instance_path"])
    assert "component_multiplier" not in repeated


_REPEAT_CALL = "self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](hidden_states)"
_LOOP_BLOCK = """        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states)
            if layer_num in self.deepstack_visual_indexes:
                item = """ + _REPEAT_CALL


@pytest.mark.parametrize("source", [
    SOURCE.replace("enumerate(self.blocks)", "enumerate(self.blocks, start=1)"),
    SOURCE.replace("enumerate(self.blocks)", "enumerate(self.blocks, 1)"),
    SOURCE.replace("hidden_states = blk(hidden_states)", "hidden_states = blk(hidden_states)\n            continue"),
    SOURCE.replace(_REPEAT_CALL, _REPEAT_CALL + " if pixel_values is not None else hidden_states"),
    SOURCE.replace(_REPEAT_CALL, "lambda: " + _REPEAT_CALL),
    SOURCE.replace(_REPEAT_CALL, "wrapper(" + _REPEAT_CALL + ")"),
    SOURCE.replace(_LOOP_BLOCK, "        if pixel_values is not None:\n" + textwrap.indent(_LOOP_BLOCK, "    ")),
    SOURCE.replace(".index(layer_num)", ".index(layer_num, start=1)"),
], ids=["enumerate-keyword", "enumerate-offset", "continue", "conditional-call", "lambda-call", "nested-call", "optional-loop", "index-keyword"])
def test_repeat_multiplier_rejects_non_guaranteed_direct_loop_calls(source):
    result = discover(source)
    repeated = next(r for r in result["roots"] if "[*]" in r["instance_path"])
    assert "component_multiplier" not in repeated
    assert repeated["scope_partial"]
    assert any(issue["reason"] == "repeated_connector_multiplicity_unresolved" for issue in result["issues"])


def test_audio_scopes_are_independent_and_wrapper_residual_stays_explicit():
    result = discover()
    other = [r for r in result["roots"] if r["component_role"] == "other"]
    assert {r["instance_path"] for r in other} == {"model.audio_tower", "model.embed_audio"}
    encoder = next(r for r in other if r["partition_scope"] == "audio_encoder")
    assert encoder["input_bindings"]["input_features"]["kind"] == "tensor"
    assert result["status"]["other"]["status"] == "partial"
    assert not any(i["reason"] == "additional_modality_components_not_partitioned" for i in result["issues"])


def test_member_name_alone_does_not_establish_vision_role():
    result = discover("""
        from torch import nn
        class Model:
            def __init__(self, config): self.visual=nn.Linear(4,4)
            def forward(self, x): return self.visual(x)
    """)
    assert not any(r["component_role"] == "vision" for r in result["roots"])
    assert result["status"]["vision"]["status"] == "unknown"


def test_unused_lm_head_is_not_automatically_counted():
    source = SOURCE.replace("return self.lm_head(self.language_model(input_ids=input_ids))", "return self.language_model(input_ids=input_ids)")
    result = discover(source)
    assert not any(r.get("partition_scope") == "language_output_head" for r in result["roots"])
