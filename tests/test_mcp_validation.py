from __future__ import annotations

import unittest
from unittest import mock

from PIL import Image

from mcp_tools.common import _parse_image_param, _validate_public_image_url
from mcp_tools.get_chain_schema import handle_get_chain_schema
from mcp_tools.get_feature_list import handle_get_feature_list
from mcp_tools.get_model_features import handle_get_model_features
from mcp_tools.run import handle_run


class McpValidationTests(unittest.TestCase):
    @staticmethod
    def _request(**overrides):
        params = {
            "task_type": "txt2img",
            "model": "Krea-2-Turbo",
            "prompt": "测试",
            "width": 1024,
            "height": 1024,
        }
        params.update(overrides)
        return params

    def test_requires_common_fields(self):
        result = handle_run({})
        self.assertEqual(result["error"]["code"], "INVALID_PARAMS")

        blank_prompt = handle_run(self._request(prompt="   "))
        self.assertEqual(blank_prompt["error"]["code"], "INVALID_PARAMS")
        self.assertIn(
            "prompt", blank_prompt["error"]["details"]["invalid_fields"]
        )

    def test_requires_task_specific_fields_before_execution(self):
        result = handle_run(
            {
                "task_type": "txt2img",
                "model": "Krea-2-Turbo",
                "prompt": "测试",
            }
        )
        self.assertEqual(result["error"]["code"], "INVALID_PARAMS")
        self.assertEqual(set(result["error"]["details"]["missing_fields"]), {"width", "height"})

    def test_batch_limit_is_enforced(self):
        result = handle_run(self._request(batch_size=999))
        self.assertEqual(result["error"]["code"], "INVALID_PARAMS")

    def test_async_execution_accepts_common_boolean_strings(self):
        for raw_value in ("true", "1", " TRUE "):
            with self.subTest(raw_value=raw_value), mock.patch(
                "mcp_tools.run.submit_background"
            ) as submit:
                result = handle_run(
                    self._request(async_execution=raw_value)
                )
                self.assertEqual(result["status"], "queued")
                self.assertIs(submit.call_args.args[2]["async_execution"], True)

        for raw_value in ("false", "0", " FALSE "):
            with self.subTest(raw_value=raw_value), mock.patch(
                "mcp_tools.run._execute_imagegen_pipeline"
            ) as execute:
                handle_run(self._request(async_execution=raw_value))
                self.assertIs(execute.call_args.args[1]["async_execution"], False)

        result = handle_run(self._request(async_execution="yes"))
        self.assertEqual(result["error"]["code"], "INVALID_PARAMS")
        self.assertIn(
            "async_execution", result["error"]["details"]["invalid_fields"]
        )

    def test_trimmed_task_type_is_forwarded_to_execution(self):
        with mock.patch("mcp_tools.run.submit_background") as submit:
            result = handle_run(
                self._request(task_type=" txt2img ", async_execution=True)
            )
        self.assertEqual(result["status"], "queued")
        submitted_params = submit.call_args.args[2]
        self.assertEqual(submitted_params["task_type"], "txt2img")

    def test_numeric_fields_are_normalized_and_bounded(self):
        with mock.patch("mcp_tools.run.submit_background") as submit:
            accepted = handle_run(
                self._request(
                    width="1024",
                    height=1024.0,
                    steps=20.0,
                    batch_size="2",
                    async_execution=True,
                )
            )
        self.assertEqual(accepted["status"], "queued")
        submitted = submit.call_args.args[2]
        self.assertEqual(submitted["width"], 1024)
        self.assertEqual(submitted["height"], 1024)
        self.assertEqual(submitted["steps"], 20)
        self.assertEqual(submitted["batch_size"], 2)

        for field, value in (
            ("height", 0),
            ("denoise", 1.1),
            ("seed", True),
            ("steps", 1.5),
        ):
            with self.subTest(field=field):
                with mock.patch("mcp_tools.run._execute_imagegen_pipeline"):
                    result = handle_run(self._request(**{field: value}))
                self.assertEqual(result["error"]["code"], "INVALID_PARAMS")
                self.assertIn(field, result["error"]["details"]["invalid_fields"])

    def test_empty_optional_numbers_behave_like_omitted_fields(self):
        fields = ("steps", "cfg", "denoise", "batch_size", "seed")
        for empty in (None, "", " \t "):
            for asynchronous in (True, False):
                with self.subTest(empty=empty, asynchronous=asynchronous), mock.patch(
                    "mcp_tools.run.submit_background"
                ) as submit, mock.patch("mcp_tools.run._execute_imagegen_pipeline") as execute:
                    request = self._request(**dict.fromkeys(fields, empty), async_execution=asynchronous)
                    result = handle_run(request)
                    if asynchronous:
                        self.assertEqual(result["status"], "queued")
                        submitted = submit.call_args.args[2]
                    else:
                        execute.assert_called_once()
                        submitted = execute.call_args.args[1]
                    for field in fields:
                        self.assertNotIn(field, submitted)
                        self.assertEqual(request[field], empty)

    def test_empty_required_numbers_remain_invalid(self):
        requests = (
            ("width", self._request()),
            ("height", self._request()),
            ("pad_left", self._request(task_type="outpaint", image="opaque-source", pad_left=0, pad_right=0, pad_top=0, pad_bottom=0)),
            ("upscale_by", self._request(task_type="hires_fix", image="opaque-source", upscale_by=1.5)),
        )
        for field, request in requests:
            for empty in (None, "", " \t "):
                with self.subTest(field=field, empty=empty), mock.patch("mcp_tools.run.submit_background") as submit:
                    result = handle_run({**request, field: empty, "async_execution": True})
                    self.assertEqual(result["error"]["code"], "INVALID_PARAMS")
                    details = result["error"]["details"]
                    self.assertIn(field, [*details.get("missing_fields", []), *details.get("invalid_fields", {})])
                    submit.assert_not_called()

    def test_zero_optional_numbers_are_not_treated_as_empty(self):
        with mock.patch("mcp_tools.run.submit_background") as submit:
            result = handle_run(self._request(cfg=0, denoise=0, seed=0, async_execution=True))
        self.assertEqual(result["status"], "queued")
        submitted = submit.call_args.args[2]
        self.assertEqual({field: submitted[field] for field in ("cfg", "denoise", "seed")}, {"cfg": 0, "denoise": 0, "seed": 0})
        rejected = handle_run(self._request(batch_size=0))
        self.assertEqual(rejected["error"]["code"], "INVALID_PARAMS")

    def test_chain_shape_and_model_capability_are_validated(self):
        invalid_shape = handle_run(self._request(chain={"injector_type": "lora"}))
        self.assertEqual(invalid_shape["error"]["code"], "INVALID_PARAMS")

        invalid_item = handle_run(self._request(chain=["lora"]))
        self.assertEqual(invalid_item["error"]["code"], "INVALID_PARAMS")

        unknown = handle_run(
            self._request(chain=[{"injector_type": "does_not_exist"}])
        )
        self.assertEqual(unknown["error"]["code"], "INVALID_PARAMS")

        unsupported = handle_run(
            self._request(chain=[{"injector_type": "qwen_image_edit"}])
        )
        self.assertEqual(unsupported["error"]["code"], "FEATURE_NOT_SUPPORTED")

    def test_supported_chain_is_forwarded_without_schema_policing(self):
        request = self._request(
            chain=[
                {
                    "injector_type": "lora",
                    "source": "Civitai",
                    "lora_value": "123",
                    "custom_field": "kept-for-forward-compatibility",
                }
            ],
            async_execution=True,
        )
        with mock.patch("mcp_tools.run.submit_background") as submit:
            result = handle_run(request)

        self.assertEqual(result["status"], "queued")
        submitted_item = submit.call_args.args[2]["chain"][0]
        self.assertEqual(
            submitted_item["custom_field"], "kept-for-forward-compatibility"
        )

    def test_legacy_boogu_alias_is_canonicalized(self):
        request = self._request(
            model="Boogu-Image-Edit-Turbo",
            chain=[{"injector_type": "boogu_edit", "image": "opaque-reference"}],
        )
        with mock.patch("mcp_tools.run.submit_background", return_value=None):
            result = handle_run({**request, "async_execution": True})
        self.assertEqual(result["status"], "queued")
        self.assertEqual(request["chain"][0]["injector_type"], "boogu_edit")

    def test_private_image_urls_are_rejected(self):
        with self.assertRaises(ValueError):
            _validate_public_image_url("http://127.0.0.1/private.png")

    def test_decoded_image_pixel_budget_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "maximum"):
            _parse_image_param(Image.new("RGB", (3000, 2000)))

    def test_fluxus_chain_schema_contract(self):
        missing = handle_get_chain_schema("")
        self.assertEqual(missing["error"]["code"], "INVALID_PARAMS")
        self.assertEqual(
            missing["error"]["details"]["missing_fields"], ["chain_type"]
        )
        self.assertEqual(handle_get_chain_schema("lora")["feature_name"], "lora")
        self.assertEqual(
            handle_get_chain_schema("style")["canonical_feature_name"], "flux1_style"
        )

    def test_fluxus_feature_discovery_can_return_full_schemas(self):
        full = handle_get_feature_list("", include_schema_on_empty=True)
        compact = handle_get_feature_list("")
        self.assertTrue(full)
        self.assertTrue(all("parameters_schema" in item for item in full))
        self.assertTrue(all("parameters_schema" not in item for item in compact))

    def test_checkpoint_level_edit_capability_is_not_overreported(self):
        regular = handle_get_model_features(
            "lightx2v/Qwen-Image-2512-Lightning"
        )
        editing = handle_get_model_features(
            "lightx2v/Qwen-Image-Edit-2511-Lightning"
        )
        self.assertNotIn("qwen_image_edit", regular["supported_features"])
        self.assertIn("qwen_image_edit", editing["supported_features"])

    def test_model_features_keep_legacy_task_list(self):
        result = handle_get_model_features("Krea-2-Turbo")
        self.assertNotIn("task_capabilities_known", result)
        self.assertIn("txt2img", result["supported_tasks"])

    def test_transport_handlers_import_without_gradio(self):
        import subprocess
        import sys

        command = (
            "import builtins; real_import = builtins.__import__; "
            "builtins.__import__ = lambda name, *a, **k: "
            "(_ for _ in ()).throw(ImportError('blocked')) "
            "if name == 'gradio' else real_import(name, *a, **k); "
            "import mcp_tools; assert callable(mcp_tools.handle_run)"
        )
        result = subprocess.run(
            [sys.executable, "-c", command],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
