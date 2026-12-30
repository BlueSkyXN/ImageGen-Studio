from __future__ import annotations

import os
import sys
import types
import unittest
import tempfile
from unittest import mock

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import gradio
except ImportError:
    gradio = None


@unittest.skipIf(gradio is None, "Gradio is not installed")
class UnifiedUiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = object
        torch_stub.cuda = types.SimpleNamespace(
            empty_cache=lambda: None, is_available=lambda: False
        )
        sys.modules.setdefault("torch", torch_stub)

        nodes_stub = types.ModuleType("comfy_integration.nodes")
        nodes_stub.SAMPLER_CHOICES = ["euler", "dpmpp_2m_sde_gpu"]
        nodes_stub.SCHEDULER_CHOICES = ["simple", "normal", "karras"]
        sys.modules["comfy_integration.nodes"] = nodes_stub

        generation_stub = types.ModuleType("core.generation_logic")
        generation_stub.generate_image_wrapper = lambda inputs, progress=None: []
        sys.modules["core.generation_logic"] = generation_stub

    def test_builds_one_workspace_and_only_high_level_public_apis(self):
        from ui.events import attach_event_handlers
        from ui.layout import build_ui

        app = build_ui(attach_event_handlers)
        config = app.get_config_file()
        self.assertLess(len(config.get("components", [])), 1000)
        self.assertLess(len(config.get("dependencies", [])), 150)
        public_names = {
            dependency.get("api_name")
            for dependency in config.get("dependencies", [])
            if dependency.get("show_api") and dependency.get("api_name")
        }
        self.assertEqual(
            public_names,
            {
                "get_task_list",
                "get_model_architecture_list",
                "get_model_list",
                "get_feature_list",
                "get_model_features",
                "run",
                "get_task_status",
                "run_imagegen",
                "get_chain_schema",
            },
        )
        input_update = next(fn for fn in app.fns.values() if getattr(fn.fn, "__qualname__", "") == "attach_input_events.<locals>.update")
        args = [component.value for component in input_update.inputs]
        args[:4] = ["reference", "lightx2v/Qwen-Image-Edit-2511-Lightning", "single", "style"]
        updates = input_update.fn(*args)
        self.assertEqual(updates[9]["value"], "multi_reference")
        self.assertEqual(updates[10]["value"], "auto")
        self.assertNotIn("value", updates[15])  # 切任务/模型只改引导，不覆盖用户 Prompt。
        self.assertFalse(updates[1]["visible"])
        self.assertFalse(updates[14]["visible"])
        args[:4] = ['reference', 'Krea-2-Turbo', 'multi_reference', 'identity']
        identity_updates = input_update.fn(*args)
        self.assertTrue(identity_updates[-2]['visible'])
        self.assertIn('图1放场景', identity_updates[15]['placeholder'])
        args[:4] = ['img2img', 'Krea-2-Turbo', 'single', 'auto']
        repaint_updates = input_update.fn(*args)
        self.assertFalse(repaint_updates[-1]['visible'])
        self.assertFalse(repaint_updates[-2]['visible'])
        run = next(fn for fn in app.fns.values() if getattr(fn.fn, "__qualname__", "") == "create_unified_run_event.<locals>.execute")
        args = [component.value for component in run.inputs]
        args[0] = "reference"
        args[1] = "lightx2v/Qwen-Image-Edit-2511-Lightning"
        failure = run.fn(types.SimpleNamespace(session_hash="test-invalid-images"), lambda *_args, **_kwargs: None, *args)
        self.assertEqual(failure[0], gradio.update())
        self.assertIn("本次未完成", failure[1])
        self.assertIn("不是本次新生成", failure[1])
        app.close()

    def test_krea_style_examples_resolve_all_images_including_sentence_end(self):
        from core.execution_plan import build_execution_plan, ExecutionPlanError
        from tests.test_execution_plan import base_inputs
        from ui.guidance import prompt_guidance

        examples = prompt_guidance("reference", "multi_reference", "Krea-2-Turbo", "style")["examples"]
        for count in (1, 2):
            values = base_inputs(task_type="reference", positive_prompt=examples[count - 1][0])
            plan = build_execution_plan(values, images=["scene", "style"][:count], reference_role="style")
            self.assertTrue(plan[0].inputs["positive_prompt"].endswith(f"image {count}."))
        with self.assertRaisesRegex(ExecutionPlanError, "本次只有 1"):
            build_execution_plan(values, images=["scene"], reference_role="style")

    def test_hidden_krea_identity_is_ignored_until_switching_back(self):
        from ui.events import attach_event_handlers, run_handlers
        from ui.layout import build_ui

        components = {}

        def attach(values, demo):
            components.update(values)
            attach_event_handlers(values, demo)

        app = build_ui(attach)
        self.addCleanup(app.close)
        run = next(fn for fn in app.fns.values()
                   if getattr(fn.fn, "__qualname__", "") == "create_unified_run_event.<locals>.execute")
        args = [component.value for component in run.inputs]
        slots = components["all_krea2_identity_edit_components_flat_studio"]
        args[run.inputs.index(slots[0])] = "scene"
        args[run.inputs.index(components["krea_ref_boost_studio"])] = 6.5
        args[run.inputs.index(components["krea_grounding_px_studio"])] = 512
        args[run.inputs.index(components["task_type_studio"])] = "txt2img"
        args[run.inputs.index(components["run_mode_studio"])] = "single"
        for model in ("Krea-2-Turbo", "circlestone-labs/Anima-Turbo-v1.0",
                      "lightx2v/Qwen-Image-Edit-2511-Lightning", "Krea-2-Turbo"):
            with self.subTest(model=model), mock.patch.object(run_handlers, "execute_generation_plan") as execute:
                args[run.inputs.index(components["base_model_studio"])] = model
                run.fn(types.SimpleNamespace(session_hash="switch-model"), lambda *a, **kw: None, *args)
                execute.assert_called_once()
                inputs = execute.call_args.args[0][0].inputs
                if model == "Krea-2-Turbo":
                    self.assertEqual(inputs["krea2_identity_edit_data"][0], "scene")
                    self.assertEqual(inputs["reference_options"], {"ref_boost": 6.5, "grounding_px": 512})
                else:
                    self.assertEqual(inputs["krea2_identity_edit_data"], [])
                    self.assertEqual(inputs["reference_options"], {})

    def test_input_context_uses_only_visible_inputs_and_current_model(self):
        from ui.events.input_handlers import input_context
        from ui.guidance import model_hint, prompt_guidance

        edit = "lightx2v/Qwen-Image-Edit-2511-Lightning"
        ref = input_context("reference", edit, "single", "style", ["new-a", "new-b"], "old-source", {"qwen_image_edit_data": ["old-ref"]})
        self.assertEqual(ref["mode"], "multi_reference")
        self.assertEqual(ref["role"], "auto")
        self.assertEqual([image for image, _ in ref["preview"]], ["new-a", "new-b"])
        self.assertFalse(ref["native"])
        unsupported = input_context("reference", "Qwen-Image", "multi_reference", "auto")
        self.assertFalse(unsupported["can_run"])
        self.assertNotIn("Qwen 图片编辑", model_hint("Qwen-Image"))
        independent = input_context("img2img", edit, "multi_independent", "auto", ["new"], "old")
        self.assertEqual(independent["preview"][0][0], "new")
        self.assertIn("当前图片", independent["prompt"]["help"])
        self.assertNotEqual(prompt_guidance("txt2img", "single", edit)["examples"], prompt_guidance("reference", "multi_reference", edit)["examples"])
        native = input_context('txt2img', 'Krea-2-Turbo', 'single', 'auto', native={
            'krea2_identity_edit_data': ['scene', 'person']})
        self.assertIn('场景', native['preview'][0][1])
        self.assertIn('人物', native['preview'][1][1])
        self.assertIn('图1放场景', native['prompt']['placeholder'])
        self.assertFalse(input_context('txt2img', 'Krea-2-Turbo', 'single', 'auto', native={
            'krea2_identity_edit_data': ['scene'], 'krea2_reference_edit_data': ['style']})['can_run'])

    def test_model_and_filter_changes_preserve_anima_krea_control_types(self):
        import inspect
        from ui.events.change_handlers import make_model_change_fn, make_update_fn

        for factory in (make_model_change_fn, make_update_fn):
            kwargs = {name: ([] if name.endswith(('_types', '_series', '_filepaths')) else None)
                      for name in inspect.signature(factory).parameters}
            controls = [object() for _ in range(6)]
            for name, control in zip(('anima_cn_types', 'anima_cn_series', 'anima_cn_filepaths',
                                     'krea2_cn_types', 'krea2_cn_series', 'krea2_cn_filepaths'), controls):
                kwargs[name] = [control]
            if factory is make_update_fn:
                kwargs.update(m_comp=object(), cat_comp=object())
                args = ['ALL', 'ALL', 'circlestone-labs/Anima-Turbo-v1.0']
            else:
                args = ['circlestone-labs/Anima-Turbo-v1.0']
            updates = factory(**kwargs)(*args)
            self.assertTrue(all(control not in updates for control in controls))

    def test_api_reference_legacy_and_batch_execution_use_shared_plan(self):
        from PIL import Image
        import gradio.processing_utils as pu
        from core import settings
        from mcp_tools import common
        from mcp_tools.run import handle_run

        red, blue = Image.new("RGB", (32, 32), "red"), Image.new("RGB", (48, 32), "blue")
        cases = [
            {"task_type": "reference", "img1": red, "图2": blue, "prompt": "图1左，img2右"},
            {"task_type": "txt2img", "chain": [{"injector_type": "qwen_image_edit", "image": red}, {"injector_type": "qwen_image_edit", "image": blue}], "prompt": "图1左，img2右"},
            {"task_type": "img2img", "images": [red, blue], "run_mode": "multi_independent", "prompt": "当前图片转水彩"},
            {"task_type": "img2img", "image": red, "prompt": "图1转水彩"},
            {"task_type": "reference", "model": "Krea-2-Turbo", "img1": red, "图2": blue,
             "prompt": "图1左，img2右", "reference_options": {"ref_boost": 6.5, "grounding_px": 512}},
        ]
        for case in cases:
            called = []

            def generate(ui_inputs, progress):
                called.append(ui_inputs)
                return [red.copy()]

            with self.subTest(task=case["task_type"]), tempfile.TemporaryDirectory() as tmp, mock.patch.object(settings, "OUTPUT_DIR", tmp), mock.patch.object(
                sys.modules["core.generation_logic"], "sd_image_pipeline", types.SimpleNamespace(run=generate), create=True
            ), mock.patch.object(pu, "save_file_to_cache", side_effect=lambda path, cache_dir: path), mock.patch.dict(common._TASKS_DB, {}, clear=True):
                response = handle_run({"model": "lightx2v/Qwen-Image-Edit-2511-Lightning", "width": 512, "height": 512, "seed": 123, **case})
                self.assertEqual(response["status"], "completed", response)
                result = response["result"]
                self.assertEqual(len(result["images"]), len(called))
                self.assertFalse(result["partial_success"])
                self.assertEqual(result["seed"], 123)
                if case["task_type"] in {"reference", "txt2img"}:
                    self.assertEqual(len(called), 1)
                    self.assertEqual(called[0]["positive_prompt"], "image 1左，image 2右")
                    key = 'krea2_identity_edit_data' if case.get('model') == 'Krea-2-Turbo' else 'qwen_image_edit_data'
                    self.assertEqual([img.getpixel((0, 0)) for img in called[0][key]], [(255, 0, 0), (0, 0, 255)])
                    self.assertEqual(len(result["image_references"]), 2)
                    if key == 'krea2_identity_edit_data':
                        self.assertEqual(result['reference_options'], case['reference_options'])
                        self.assertEqual(called[0]['reference_options'], case['reference_options'])
                elif case.get("images"):
                    self.assertEqual(len(called), 2)
                    self.assertEqual([values["img2img_image"].size for values in called], [(32, 32), (48, 32)])
                    self.assertEqual(called[0]["img2img_denoise"], 0.7)

    def test_reference_budget_rejects_oversized_advanced_image(self):
        from PIL import Image

        from core.pipelines.pipeline_input_processor import (
            _validate_reference_image_budget,
        )

        with self.assertRaises(gradio.Error):
            _validate_reference_image_budget(
                {"reference_latent_data": [Image.new("1", (3000, 2000))]}
            )

    def test_api_partial_result_keeps_source_mapping_and_explicit_failure(self):
        from PIL import Image
        import gradio.processing_utils as pu
        from core import settings
        from mcp_tools import common
        from mcp_tools.run import handle_run

        def generate(ui_inputs, progress):
            return [ui_inputs["img2img_image"]] if ui_inputs["_source_image_index"] == 1 else []

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(settings, "OUTPUT_DIR", tmp), mock.patch.object(
            sys.modules["core.generation_logic"], "sd_image_pipeline", types.SimpleNamespace(run=generate), create=True
        ), mock.patch.object(pu, "save_file_to_cache", side_effect=lambda path, cache_dir: path), mock.patch.dict(common._TASKS_DB, {}, clear=True), self.assertLogs("core.execution_plan", level="ERROR"):
            response = handle_run({"task_type": "img2img", "model": "Krea-2-Turbo", "prompt": "当前图片转水彩", "run_mode": "multi_independent", "images": [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))]})
            self.assertEqual(response["status"], "completed")
            self.assertEqual(len(response["result"]["images"]), 1)
            self.assertTrue(response["result"]["partial_success"])
            self.assertEqual([job["source_index"] for job in response["result"]["jobs"]], [1, 2])
            self.assertEqual(response["result"]["jobs"][1]["status"], "failed")

    def test_model_download_preflight_preserves_disk_reserve(self):
        from imagegen_utils.app_utils import _assert_download_space

        usage = types.SimpleNamespace(total=10, used=9, free=1)
        with (
            mock.patch("shutil.disk_usage", return_value=usage),
            self.assertRaises(gradio.Error),
        ):
            _assert_download_space(100, "model.safetensors", "/tmp")


if __name__ == "__main__":
    unittest.main()
