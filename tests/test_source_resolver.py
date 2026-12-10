"""Read-only source entry resolution; repository Python is never executed."""
import builtins
from copy import deepcopy
from importlib import metadata
from unittest.mock import Mock, patch
import unittest

from model_analysis.source_resolver import package_loader, resolve_sources


def installed(name):
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def model(config=None, *, library="transformers", mid="test/model", variant="base"):
    return {"model_id": mid, "snapshot_sha": "a" * 40, "variant": variant,
            "observed_at": "2026-12-09T00:00:00Z", "hub": {"library_name": library, "siblings": []},
            "configs": {"config.json": deepcopy(config)} if config is not None else {}, "sources": {}}


@unittest.skipUnless(installed("transformers"), "requires local transformers source distribution")
class PackageResolutionTests(unittest.TestCase):
    def test_exact_vit_entry_reads_source_without_importing_model_implementations(self):
        row = model({"architectures": ["ViTForImageClassification"], "model_type": "vit"})
        real_import = builtins.__import__

        def no_model_import(name, *args, **kwargs):
            if name.startswith(("transformers", "diffusers")):
                raise AssertionError("Implementation import is forbidden: " + name)
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=no_model_import):
            result = resolve_sources(row)
        self.assertEqual(len(result["entries"]), 1)
        entry = result["entries"][0]
        self.assertEqual(entry["entry_module"], "transformers.models.vit.modeling_vit")
        self.assertEqual(entry["class_name"], "ViTForImageClassification")
        self.assertEqual(entry["method_names"], ["forward"])
        self.assertEqual(entry["scope"], "declared_library")
        self.assertEqual(entry["library_version"], metadata.version("transformers"))
        source = result["package_loader"](entry["entry_module"])
        self.assertIn("class ViTForImageClassification", source["text"])
        self.assertTrue(source["path"].endswith("modeling_vit.py"))
        self.assertEqual(len(source["source_sha256"]), 64)

    def test_current_qwen_configuration_uses_declared_implementation(self):
        row = model({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}, mid="Qwen/Qwen3.8-27B")
        result = resolve_sources(row)
        if not result["entries"]:
            self.skipTest("installed transformers version does not contain qwen3_5")
        self.assertEqual(result["entries"][0]["class_name"], "Qwen3_5ForConditionalGeneration")
        self.assertEqual(result["entries"][0]["entry_module"], "transformers.models.qwen3_5.modeling_qwen3_5")
        self.assertNotIn("llama", result["entries"][0]["entry_module"])

    def test_unknown_class_does_not_substitute_generic_architecture(self):
        result = resolve_sources(model({"architectures": ["NotAnInstalledVisionModel"], "model_type": "vit"}))
        self.assertEqual(result["entries"], [])
        self.assertTrue(any(issue["type"] == "declared_class_unavailable" for issue in result["issues"]))

    def test_missing_architecture_uses_only_exact_task_mapping_as_reference(self):
        row = model({"model_type": "vit"})
        row["hub"]["pipeline_tag"] = "image-classification"
        result = resolve_sources(row)
        self.assertEqual(len(result["entries"]), 1)
        entry = result["entries"][0]
        self.assertEqual(entry["class_name"], "ViTForImageClassification")
        self.assertEqual(entry["scope"], "reference_auto_mapping")
        self.assertEqual(entry["mapping_evidence"]["mapping"], "MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES")
        self.assertEqual(entry["mapping_evidence"]["version"], metadata.version("transformers"))

    def test_hub_architecture_fallback_is_attributed_and_conflict_keeps_pinned_file(self):
        row = model()
        row["hub"]["config"] = {"architectures": ["ViTForImageClassification"], "model_type": "vit"}
        entry = resolve_sources(row)["entries"][0]
        self.assertEqual(entry["declaration_source"], "hub.config.architectures")
        self.assertEqual(entry["confidence"], "medium")
        row["configs"]["config.json"] = {"architectures": ["ViTModel"], "model_type": "vit"}
        result = resolve_sources(row)
        self.assertEqual(result["entries"][0]["class_name"], "ViTModel")
        self.assertTrue(any(issue["type"] == "configuration_metadata_conflict" for issue in result["issues"]))

    def test_quantization_and_adapter_paths_are_references_not_variant_proof(self):
        for variant in ("quantized", "adapter_unmerged", "adapter_unknown"):
            with self.subTest(variant=variant):
                result = resolve_sources(model({"architectures": ["ViTModel"], "model_type": "vit"}, variant=variant))
                self.assertIn("reference", result["entries"][0]["scope"])
                self.assertTrue(any(issue["type"] == "execution_variant_not_resolved" for issue in result["issues"]))

    def test_package_loader_is_shared_and_rejects_path_traversal(self):
        a = resolve_sources(model({"architectures": ["ViTModel"]}, mid="test/a"))
        b = resolve_sources(model({"architectures": ["ViTModel"]}, mid="test/b"))
        self.assertIs(a["package_loader"], b["package_loader"])
        self.assertIs(a["package_loader"]("transformers.models.vit.modeling_vit"),
                      b["package_loader"]("transformers.models.vit.modeling_vit"))
        self.assertIsNone(package_loader("transformers.../etc/passwd"))
        self.assertIsNone(package_loader("os"))


@unittest.skipUnless(installed("transformers") and installed("diffusers"), "requires installed package source distributions")
class PipelineResolutionTests(unittest.TestCase):
    def test_sdxl_pipeline_and_enabled_components_use_actual_declared_classes(self):
        row = model(library="diffusers", mid="stabilityai/stable-diffusion-xl-base-1.0")
        row["configs"]["model_index.json"] = {
            "_class_name": "StableDiffusionXLPipeline",
            "text_encoder": ["transformers", "CLIPTextModel"],
            "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "scheduler": ["diffusers", "EulerDiscreteScheduler"],
            "image_encoder": [None, None], "feature_extractor": None,
        }
        result = resolve_sources(row)
        entries = {entry["component"]: entry for entry in result["entries"]}
        self.assertEqual(set(entries), {"pipeline", "text_encoder", "text_encoder_2", "unet", "vae", "scheduler"})
        self.assertEqual(entries["pipeline"]["class_name"], "StableDiffusionXLPipeline")
        self.assertEqual(entries["pipeline"]["method_names"], ["__call__"])
        self.assertEqual(entries["unet"]["entry_module"], "diffusers.models.unets.unet_2d_condition")
        self.assertEqual(entries["scheduler"]["method_names"], ["step", "scale_model_input"])
        self.assertNotIn("image_encoder", entries["pipeline"]["enabled_components"])
        for entry in entries.values():
            self.assertIn("model_index.json", entry["declaration_evidence_url"])

    def test_hub_only_pipeline_does_not_invent_default_components(self):
        row = model(library="diffusers")
        row["hub"]["config"] = {"diffusers": {"_class_name": "StableDiffusionXLPipeline"}}
        result = resolve_sources(row)
        self.assertEqual(len(result["entries"]), 1)
        entry = result["entries"][0]
        self.assertEqual(entry["component"], "pipeline")
        self.assertEqual(entry["component_configuration_status"], "unknown")
        self.assertIsNone(entry["enabled_components"])
        self.assertEqual(entry["declaration_source"], "hub.config.diffusers._class_name")


class RepositoryResolutionTests(unittest.TestCase):
    def custom_model(self):
        return model({"architectures": ["CustomModel"], "auto_map": {"AutoModel": "modeling_custom.CustomModel"}})

    def test_collected_repository_source_is_never_executed(self):
        row = self.custom_model()
        row["sources"]["modeling_custom.py"] = {
            "text": "raise RuntimeError('never execute repository code')\nclass CustomModel:\n    def forward(self, x): return x\n",
            "url": "https://huggingface.co/test/model/blob/" + "a" * 40 + "/modeling_custom.py",
            "sha": "a" * 40,
        }
        result = resolve_sources(row)
        self.assertEqual(result["entries"][0]["scope"], "declared_repository")
        self.assertEqual(result["entries"][0]["class_name"], "CustomModel")
        source = result["load_module"](result["entries"][0]["entry_module"])
        self.assertIn("never execute repository code", source["text"])

    def test_callback_reads_only_exact_declared_entry_and_requested_sibling_import(self):
        row = self.custom_model()
        row["hub"]["siblings"] = [{"rfilename": filename} for filename in ("modeling_custom.py", "layers.py", "unrelated.py")]
        texts = {"modeling_custom.py": "from .layers import Layer\nclass CustomModel:\n    pass\n",
                 "layers.py": "class Layer:\n    pass\n"}
        callback = Mock(side_effect=lambda model, filename: {"text": texts[filename], "sha": "a" * 40, "url": "https://example.test/" + filename})
        result = resolve_sources(row, load_repository_file=callback)
        self.assertEqual([call.args[1] for call in callback.call_args_list], ["modeling_custom.py"])
        source = result["load_module"](result["repository_namespace"] + ".layers")
        self.assertIn("class Layer", source["text"])
        self.assertEqual([call.args[1] for call in callback.call_args_list], ["modeling_custom.py", "layers.py"])
        self.assertIsNone(result["load_module"](result["repository_namespace"] + ".not_listed"))
        self.assertEqual(callback.call_count, 2)

    def test_callback_is_blocked_without_snapshot_or_declared_file(self):
        for sha, siblings in [(None, [{"rfilename": "modeling_custom.py"}]), ("a" * 40, [])]:
            with self.subTest(sha=sha, siblings=siblings):
                row = self.custom_model()
                row["snapshot_sha"], row["hub"]["siblings"] = sha, siblings
                callback = Mock()
                self.assertEqual(resolve_sources(row, load_repository_file=callback)["entries"], [])
                callback.assert_not_called()

    def test_cross_repository_auto_map_does_not_load_or_substitute_local_architecture(self):
        row = model({"architectures": ["ViTModel"], "model_type": "vit",
                     "auto_map": {"AutoModel": "external/repo--modeling_custom.CustomModel"}})
        callback = Mock()
        result = resolve_sources(row, load_repository_file=callback)
        self.assertEqual(result["entries"], [])
        self.assertTrue(any(issue["type"] == "cross_repository_auto_map_unresolved" for issue in result["issues"]))
        callback.assert_not_called()

    def test_mismatched_repository_revision_cannot_be_used(self):
        row = self.custom_model()
        row["sources"]["modeling_custom.py"] = {"text": "class CustomModel: pass", "sha": "b" * 40}
        result = resolve_sources(row)
        self.assertEqual(result["entries"], [])
        self.assertTrue(any(issue["type"] == "repository_source_revision_mismatch" for issue in result["issues"]))

    def test_hub_auto_map_fallback_retains_metadata_provenance(self):
        row = self.custom_model()
        row["hub"]["config"] = row["configs"].pop("config.json")
        row["sources"]["modeling_custom.py"] = {"text": "class CustomModel: pass", "sha": "a" * 40}
        entry = resolve_sources(row)["entries"][0]
        self.assertEqual(entry["declaration_source"], "hub.config.auto_map.AutoModel")
        self.assertIn("/api/models/test/model", entry["declaration_evidence_url"])
        self.assertEqual(entry["confidence"], "medium")

    def test_repository_reads_are_bounded(self):
        row = self.custom_model()
        row["hub"]["siblings"] = [{"rfilename": "modeling_custom.py"}, {"rfilename": "layers.py"}]
        callback = Mock(return_value={"text": "class CustomModel: pass", "sha": "a" * 40})
        result = resolve_sources(row, {"source_max_repo_files": 1}, load_repository_file=callback)
        self.assertIsNone(result["load_module"](result["repository_namespace"] + ".layers"))
        self.assertEqual(callback.call_count, 1)
        self.assertTrue(any(issue["type"] == "repository_source_file_limit" for issue in result["issues"]))


if __name__ == "__main__":
    unittest.main()
