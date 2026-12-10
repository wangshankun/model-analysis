"""Semantic lineage and coverage tests use offline, constructed Hub evidence."""
import copy
import unittest

from model_analysis.lineage import build_lineage


def model(mid, config=None, *, likes=None, library="transformers", **kwargs):
    row = {
        "model_id": mid, "source_row": 2, "primary_scene": "理解",
        "supported_scenes": ["理解"], "legacy": {},
        "hub": {"library_name": library}, "configs": {}, "sources": {},
        "snapshot_sha": "a" * 40, "observed_at": "2026-12-09T00:00:00Z",
        "metadata_status": "ok", "errors": [],
    }
    if config is not None:
        row["configs"]["config.json"] = copy.deepcopy(config)
    if likes is not None:
        row["hub"]["likes"] = likes
    row.update(kwargs)
    return row


CONFIG = {
    "model_type": "qwen2_vl", "architectures": ["Qwen2VLForConditionalGeneration"],
    "hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4,
    "intermediate_size": 256, "vocab_size": 1000,
}


class LineageTests(unittest.TestCase):
    def test_identical_structure_preserves_coverage_and_chooses_hot_member(self):
        a, b = model("org/base", CONFIG, likes=2), model("community/tuned", CONFIG, likes=20)
        b["hub"]["cardData"] = {"base_model": "org/base", "base_model_relation": "finetune"}
        original = copy.deepcopy([a, b])
        result = build_lineage([a, b])
        self.assertEqual([a, b], original)
        self.assertEqual(len(result["groups"]), 1)
        self.assertEqual(result["groups"][0]["member_count"], 2)
        self.assertEqual(result["groups"][0]["representative_id"], "community/tuned")
        self.assertEqual(result["models"][1]["parent_ids"], ["org/base"])
        self.assertEqual(sum(g["member_count"] for g in result["groups"]), 2)

    def test_multiple_parents_and_external_ancestor(self):
        row = model("org/merged", CONFIG)
        row["hub"]["baseModels"] = [{"relation": "merge", "models": [
            {"id": "external/one"}, {"id": "external/two"}]}]
        result = build_lineage([row])
        self.assertEqual(len(result["edges"]), 2)
        self.assertTrue(all(not e["in_catalog"] for e in result["edges"]))
        self.assertEqual(len(result["models"]), 1)
        self.assertEqual(result["representatives"][0]["model_id"], "org/merged")

    def test_quantization_and_unmerged_lora_are_distinct(self):
        base = model("org/base", CONFIG)
        quant = model("org/quant", CONFIG)
        quant["configs"]["config.json"]["quantization_config"] = {"quant_method": "awq", "bits": 4}
        lora = model("org/lora", CONFIG)
        lora["configs"]["adapter_config.json"] = {"base_model_name_or_path": "org/base", "peft_type": "LORA", "r": 8}
        merged = copy.deepcopy(lora)
        merged["model_id"] = "org/merged_lora"
        merged["configs"]["adapter_config.json"]["merged"] = True
        result = build_lineage([base, quant, lora, merged])
        self.assertEqual(len(result["groups"]), 4)
        self.assertEqual([m["variant"] for m in result["models"]],
                         ["base", "quantized", "adapter_unmerged", "adapter_merged"])

    def test_same_publisher_different_architecture_not_grouped(self):
        other = {**CONFIG, "model_type": "qwen2_5_vl", "architectures": ["Qwen2_5VLForConditionalGeneration"]}
        result = build_lineage([model("Qwen/v2", CONFIG), model("Qwen/v2.5", other)])
        self.assertEqual(len(result["groups"]), 2)
        self.assertNotEqual(*(m["architecture_family"] for m in result["models"]))

    def test_shape_changes_split_group_but_not_family(self):
        large = {**CONFIG, "hidden_size": 256, "num_hidden_layers": 8}
        result = build_lineage([model("org/small", CONFIG), model("org/large", large)])
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(*(m["architecture_family"] for m in result["models"]))

    def test_classifier_label_count_is_structural_but_label_names_are_not(self):
        small = {**CONFIG, "architectures": ["ViTForImageClassification"],
                 "id2label": {"0": "cat", "1": "dog"}}
        renamed = {**small, "id2label": {"0": "indoor", "1": "outdoor"}}
        large = {**small, "id2label": {"0": "cat", "1": "dog", "2": "bird"}}
        result = build_lineage([model("org/small", small), model("org/renamed", renamed),
                                model("org/large", large)])
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(result["models"][0]["analysis_group_id"], result["models"][1]["analysis_group_id"])
        self.assertNotEqual(result["models"][0]["analysis_group_id"], result["models"][2]["analysis_group_id"])

    def test_cycle_is_reported_and_component_cycle_is_not_inheritance(self):
        a, b = model("org/a", CONFIG), model("org/b", CONFIG)
        a["hub"]["cardData"] = {"base_model": "org/b"}
        b["hub"]["cardData"] = {"base_model": "org/a"}
        result = build_lineage([a, b])
        self.assertTrue(all(edge["cycle"] for edge in result["edges"]))
        self.assertEqual(sum(i["type"] == "lineage_cycle" for i in result["issues"]), 1)
        self.assertTrue(all(m["lineage_confidence"] == "conflict" for m in result["models"]))

    def test_missing_configuration_or_implementation_never_blind_merges(self):
        rows = [model("org/a"), model("org/b"), model("org/c", CONFIG, library=None),
                model("org/d", CONFIG, library=None)]
        result = build_lineage(rows)
        self.assertEqual(len(result["groups"]), 4)
        self.assertTrue(all(g["confidence"] == "unverified" for g in result["groups"]))

    def test_readme_parent_component_and_name_candidate(self):
        a = model("org/base", CONFIG)
        b = model("community/base-GGUF")
        c = model("org/explicit")
        c["sources"]["README.md"] = {
            "text": "This model was quantized from [Base](https://huggingface.co/org/base).\nText encoder: external/clip\n",
            "url": "https://example.test/pinned-readme", "sha": "a" * 40,
        }
        result = build_lineage([a, b, c])
        edge_map = {(e["child_id"], e["relation"]): e for e in result["edges"]}
        self.assertEqual(edge_map["community/base-GGUF", "candidate"]["confidence"], "low")
        self.assertEqual(edge_map["org/explicit", "quantized"]["parent_id"], "org/base")
        self.assertEqual(edge_map["org/explicit", "component"]["parent_id"], "external/clip")
        self.assertEqual(result["models"][2]["parent_ids"], ["org/base"])
        self.assertEqual(result["models"][1]["parent_ids"], [])

    def test_conflicting_relations_and_corroborating_sources_retained(self):
        row = model("org/child", CONFIG)
        row["hub"].update(baseModels=[{"relation": "quantized", "models": [{"id": "org/base"}]}],
                          cardData={"base_model": "org/base", "base_model_relation": "finetune"},
                          tags=["base_model:quantized:org/base"])
        result = build_lineage([row])
        self.assertEqual(len(result["edges"]), 2)
        self.assertTrue(all(e["conflict"] for e in result["edges"]))
        quant = next(e for e in result["edges"] if e["relation"] == "quantized")
        self.assertEqual(len(quant["evidence"]), 2)

    def test_missing_hotness_ranks_after_observed_zero(self):
        result = build_lineage([model("a/unknown", CONFIG), model("z/known", CONFIG, likes=0)])
        self.assertEqual(result["groups"][0]["representative_id"], "z/known")

    def test_different_custom_implementations_do_not_merge(self):
        config = {**CONFIG, "auto_map": {"AutoModel": "modeling.CustomModel"}}
        a, b = model("org/a", config), model("org/b", config)
        a["sources"]["modeling.py"] = {"text": "class CustomModel: pass", "url": "a"}
        b["sources"]["modeling.py"] = {"text": "class CustomModel: changed = True", "url": "b"}
        result = build_lineage([a, b])
        self.assertEqual(len(result["groups"]), 2)

    def test_scene_membership_does_not_duplicate_models(self):
        a, b = model("org/a", CONFIG), model("org/b", CONFIG)
        b.update(primary_scene="图像生成", supported_scenes=["理解", "图像生成"])
        result = build_lineage([a, b])
        self.assertEqual(len(result["models"]), 2)
        self.assertEqual(sum(g["member_count"] for g in result["groups"]), 2)
        self.assertEqual(result["models"][1]["supported_scenes"], ["理解", "图像生成"])
        self.assertEqual(len(result["groups"]), 2)

    def test_pipeline_requires_component_configuration_before_sharing(self):
        pipeline = {"_class_name": "StableDiffusionPipeline",
                    "unet": ["diffusers", "UNet2DConditionModel"],
                    "vae": ["diffusers", "AutoencoderKL"]}
        rows = [model("org/a", library="diffusers"), model("org/b", library="diffusers")]
        for row in rows:
            row["configs"] = {"model_index.json": pipeline,
                              "unet/config.json": {"_class_name": "UNet2DConditionModel",
                                                   "block_out_channels": [32, 64], "layers_per_block": 2}}
        result = build_lineage(rows)
        self.assertEqual(len(result["groups"]), 2)
        self.assertTrue(all(g["confidence"] == "unverified" for g in result["groups"]))
        for row in rows:
            row["configs"]["vae/config.json"] = {"_class_name": "AutoencoderKL",
                                                   "block_out_channels": [16, 32], "layers_per_block": 2}
        result = build_lineage(rows)
        self.assertEqual(len(result["groups"]), 1)

    def test_long_chain_avoids_recursion_failure(self):
        rows = [model(f"org/model-{i}") for i in range(1100)]
        for index, row in enumerate(rows[:-1]):
            row["hub"]["cardData"] = {"base_model": rows[index + 1]["model_id"]}
        result = build_lineage(rows)
        self.assertEqual(len(result["edges"]), 1099)
        self.assertFalse(any(e["cycle"] for e in result["edges"]))
        self.assertEqual(result["models"][0]["root_parent_ids"], ["org/model-1099"])
        self.assertEqual(len({m["lineage_family_id"] for m in result["models"]}), 1)

    def test_name_only_quantization_cannot_claim_configuration_equivalence(self):
        result = build_lineage([model("org/base", CONFIG), model("one/base-GGUF", CONFIG),
                                model("two/base-GGUF", CONFIG)])
        self.assertEqual(len(result["groups"]), 3)
        self.assertTrue(all(m["parent_ids"] == [] for m in result["models"]))

    def test_terminal_roots_include_external_ancestors_and_multi_parent_sets(self):
        a, b = model("org/a", CONFIG), model("org/b", CONFIG)
        a["hub"]["cardData"] = {"base_model": "external/root-a", "base_model_relation": "finetune"}
        b["hub"]["cardData"] = {"base_model": "external/root-b", "base_model_relation": "finetune"}
        merged, reordered = model("org/merged"), model("org/reordered")
        for child, parents in [(merged, ["org/a", "org/b"]), (reordered, ["org/b", "org/a"])]:
            child["hub"]["cardData"] = {"base_model": parents, "base_model_relation": "merge"}
        result = build_lineage([a, b, merged, reordered])
        by_id = {m["model_id"]: m for m in result["models"]}
        self.assertEqual(by_id["org/merged"]["root_parent_ids"], ["external/root-a", "external/root-b"])
        self.assertEqual(by_id["org/merged"]["lineage_family_id"], by_id["org/reordered"]["lineage_family_id"])
        self.assertNotEqual(by_id["org/a"]["lineage_family_id"], by_id["org/b"]["lineage_family_id"])
        self.assertEqual(len(result["models"]), 4)
        self.assertTrue(by_id["org/merged"]["architecture_family"].startswith("unknown:"))

    def test_parent_architecture_inference_never_merges_execution_groups(self):
        base = model("org/base", CONFIG)
        children = []
        for name, relation in [("quant", "quantized"), ("adapter", "adapter"),
                               ("tuned", "finetune"), ("distilled", "distillation")]:
            child = model("org/" + name)
            child["hub"]["cardData"] = {"base_model": "org/base", "base_model_relation": relation}
            children.append(child)
        # The historical structure remains preserved, but is not current proof.
        children[2]["legacy"] = {"Structure": "historical-unverified-class"}
        result = build_lineage([base, *children])
        by_id = {m["model_id"]: m for m in result["models"]}
        family = by_id["org/base"]["architecture_family"]
        for name in ("quant", "adapter", "tuned"):
            item = by_id["org/" + name]
            self.assertEqual(item["architecture_family"], family)
            self.assertEqual(item["architecture_family_source"], "parent_metadata_inference")
            self.assertEqual(item["architecture_family_confidence"], "medium")
            self.assertEqual(item["architecture_family_parent_id"], "org/base")
        self.assertTrue(by_id["org/distilled"]["architecture_family"].startswith("unknown:"))
        self.assertEqual(len({m["lineage_family_id"] for m in result["models"]}), 1)
        self.assertEqual(len({m["analysis_group_id"] for m in result["models"]}), 5)
        self.assertEqual(sum(g["member_count"] for g in result["groups"]), 5)

    def test_architecture_inference_requires_single_high_confidence_parent(self):
        base = model("org/base", CONFIG)
        other = model("org/other", {**CONFIG, "model_type": "other_type"})
        weak = model("org/weak")
        weak["sources"]["README.md"] = {"text": "Quantized from: org/base", "url": "local:weak"}
        multiple = model("org/multiple")
        multiple["hub"]["cardData"] = {"base_model": ["org/base", "org/other"], "base_model_relation": "quantized"}
        conflict = model("org/conflict")
        conflict["hub"].update(baseModels=[{"relation": "quantized", "models": [{"id": "org/base"}]}],
                               cardData={"base_model": "org/base", "base_model_relation": "finetune"})
        own = model("org/own", {"model_type": "independent"})
        own["hub"]["cardData"] = {"base_model": "org/base", "base_model_relation": "quantized"}
        result = build_lineage([base, other, weak, multiple, conflict, own])
        for item in result["models"][2:]:
            self.assertNotEqual(item["architecture_family_source"], "parent_metadata_inference")
        self.assertEqual(result["models"][4]["root_parent_ids"], ["org/conflict"])
        self.assertNotEqual(result["models"][-1]["architecture_family"], result["models"][0]["architecture_family"])

    def test_candidate_component_and_cycle_edges_do_not_define_roots(self):
        base, candidate = model("org/base", CONFIG), model("community/base-GGUF")
        component = model("org/component")
        component["sources"]["README.md"] = {"text": "Text encoder: org/base", "url": "local:component"}
        a, b = model("org/cycle-a"), model("org/cycle-b")
        a["hub"]["cardData"] = {"base_model": "org/cycle-b", "base_model_relation": "quantized"}
        b["hub"]["cardData"] = {"base_model": "org/cycle-a", "base_model_relation": "quantized"}
        result = build_lineage([base, candidate, component, a, b])
        self.assertTrue(all(m["root_parent_ids"] == [m["model_id"]] for m in result["models"]))
        self.assertEqual(len({m["lineage_family_id"] for m in result["models"]}), 5)

    def test_external_root_family_id_is_case_insensitive(self):
        a, b = model("org/a"), model("org/b")
        a["hub"]["cardData"] = {"base_model": "External/Base", "base_model_relation": "quantized"}
        b["hub"]["cardData"] = {"base_model": "external/base", "base_model_relation": "quantized"}
        result = build_lineage([a, b])
        self.assertEqual(result["models"][0]["lineage_family_id"], result["models"][1]["lineage_family_id"])
        self.assertTrue(all(m["architecture_family_source"] == "unknown" for m in result["models"]))

    def test_duplicate_model_ids_fail_explicitly(self):
        with self.assertRaises(ValueError):
            build_lineage([model("org/a"), model("ORG/A")])


if __name__ == "__main__":
    unittest.main()
