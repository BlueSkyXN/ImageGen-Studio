from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml


class _StubNode:
    FUNCTION = "run"
    NODE_NAME = "Stub node"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": ""})}}


def _load_assembler_module():
    """Load the assembler against a tiny node registry, without ComfyUI."""

    stub_nodes = types.ModuleType("comfy_integration.nodes")
    stub_nodes.NODE_CLASS_MAPPINGS = {
        "TestNode": _StubNode,
    }
    with mock.patch.dict(sys.modules, {"comfy_integration.nodes": stub_nodes}):
        module = importlib.import_module("core.workflow_assembler")
    return module


class WorkflowAssemblerValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assembler_module = _load_assembler_module()

    def _recipe(self, content: str):
        root = tempfile.TemporaryDirectory()
        path = Path(root.name) / "recipe.yaml"
        path.write_text(content, encoding="utf-8")
        self.addCleanup(root.cleanup)
        return path

    def test_required_import_missing_is_not_treated_as_optional(self):
        path = self._recipe('imports:\n  - "missing.yaml"\n')
        module = self.assembler_module
        with (
            mock.patch.object(module, "discover_injectors", return_value={}),
            mock.patch.object(module, "get_registered_features", return_value={}),
            self.assertRaises(FileNotFoundError),
        ):
            module.WorkflowAssembler(str(path))

    def test_optional_import_requires_explicit_marker(self):
        path = self._recipe(
            'imports:\n  - path: "missing.yaml"\n    optional: true\n'
        )
        module = self.assembler_module
        with (
            mock.patch.object(module, "discover_injectors", return_value={}),
            mock.patch.object(module, "get_registered_features", return_value={}),
        ):
            assembler = module.WorkflowAssembler(str(path))
        self.assertEqual(assembler.recipe["nodes"], {})

    def test_enabled_feature_without_importable_injector_is_ignored(self):
        path = self._recipe("nodes: {}\n")
        module = self.assembler_module
        with (
            mock.patch.object(module, "FEATURES_CONFIG", {"test": {"enabled_chains": ["broken"]}}),
            mock.patch.object(module, "discover_injectors", return_value={}),
            mock.patch.object(module, "get_registered_features", return_value={"broken": {"chain_type": "dynamic_broken_chains"}}),
        ):
            assembler = module.WorkflowAssembler(
                str(path), dynamic_values={"model_type": "test"}
            )
        self.assertEqual(assembler.injector_order, [])

    def test_preparation_only_feature_does_not_require_injector(self):
        path = self._recipe("nodes: {}\n")
        module = self.assembler_module
        with (
            mock.patch.object(module, "FEATURES_CONFIG", {"test": {"enabled_chains": ["embedding"]}}),
            mock.patch.object(module, "discover_injectors", return_value={}),
            mock.patch.object(module, "get_registered_features", return_value={}),
        ):
            assembler = module.WorkflowAssembler(str(path), dynamic_values={"model_type": "test"})
        self.assertEqual(assembler.injector_order, [])

    def test_static_recipe_targets_keep_legacy_tolerant_behavior(self):
        module = self.assembler_module
        cases = [
            (
                "connections:\n  - from: missing:0\n    to: source:value\n",
                {"source": "x"},
                "value",
            ),
            (
                "ui_map:\n  source_value: missing:value\n",
                {"source_value": "x"},
                "value",
            ),
            (
                "nodes:\n  source:\n    class_type: TestNode\n    params:\n      unknown: x\n",
                {},
                "value",
            ),
        ]
        for suffix, values, expected in cases:
            with self.subTest(suffix=suffix):
                path = self._recipe(
                    "nodes:\n  source:\n    class_type: TestNode\n" + suffix
                )
                with (
                    mock.patch.object(module, "discover_injectors", return_value={}),
                    mock.patch.object(module, "get_registered_features", return_value={}),
                ):
                    assembler = module.WorkflowAssembler(str(path))
                    workflow = assembler.assemble(values)
                    self.assertEqual(workflow["1"]["inputs"][expected], "")

    def test_recipe_dynamic_chain_without_injector_is_ignored(self):
        path = self._recipe(
            "nodes: {}\ndynamic_missing_chains:\n  missing_chain: {}\n"
        )
        module = self.assembler_module
        with (
            mock.patch.object(module, "discover_injectors", return_value={}),
            mock.patch.object(module, "get_registered_features", return_value={}),
        ):
            assembler = module.WorkflowAssembler(str(path))
        self.assertEqual(assembler.assemble({}), {})

    def test_assemble_resets_workflow_state_between_calls(self):
        path = self._recipe("nodes:\n  source:\n    class_type: TestNode\n")
        module = self.assembler_module
        with (
            mock.patch.object(module, "discover_injectors", return_value={}),
            mock.patch.object(module, "get_registered_features", return_value={}),
        ):
            assembler = module.WorkflowAssembler(str(path))
        first = assembler.assemble({}).copy()
        second = assembler.assemble({})
        self.assertEqual(first, second)
        self.assertEqual(list(second), ["1"])


class PiDMappingTests(unittest.TestCase):
    def test_checkpoint_registry_root_and_unknown_architecture(self):
        pid = importlib.import_module("chain_injectors.pid_injector")
        config = {
            "Checkpoint": {
                "Qwen-Image": {
                    "models": [{"components": {"unet": "qwen.safetensors"}}]
                }
            }
        }
        self.assertEqual(
            pid.find_model_architecture("qwen.safetensors", config), "qwen-image"
        )
        with self.assertRaisesRegex(RuntimeError, "未映射"):
            pid.resolve_pid_settings("lumina", {"flux1": {"unet_name": "pid.safetensors", "latent_format": "flux"}})

    def test_every_pid_enabled_architecture_has_an_explicit_mapping(self):
        root = Path(__file__).resolve().parents[1]
        features = yaml.safe_load(
            (root / "yaml" / "image_gen_features.yaml").read_text("utf-8")
        )
        pid_config = yaml.safe_load(
            (root / "yaml" / "pid.yaml").read_text("utf-8")
        )
        enabled = {
            model_type
            for model_type, config in features.items()
            if "pid" in (config.get("enabled_chains") or [])
        }
        mapped = {
            architecture
            for item in pid_config.get("PiD", [])
            for architecture in item.get("architectures", [])
        }
        self.assertTrue(enabled.issubset(mapped))

if __name__ == "__main__":
    unittest.main()
