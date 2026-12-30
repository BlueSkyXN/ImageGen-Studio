"""使用真实配方与 injector 检查最终输出依赖，不执行模型或图片节点。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from core.settings import ARCHITECTURES_CONFIG, MODEL_MAP_CHECKPOINT


RECIPE = Path(__file__).resolve().parents[1] / "core/pipelines/workflow_recipes/unified_recipe.yaml"
QWEN_EDIT = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LORA = {"lora_name": "user.safetensors", "strength_model": 0.8, "strength_clip": 0.8}
REGION = {"prompt": "flowers", "x": 48, "y": 32, "width": 256, "height": 128, "strength": 0.7}
CONTROL = {"control_net_name": "union.safetensors", "image": "depth.png", "strength": 0.6}


def _node_template(kind):
    inputs = dict.fromkeys(LORA) if kind == "LoraLoader" else {}
    return {"class_type": kind, "inputs": inputs, "_meta": {}}


class WorkflowConnectionTests(unittest.TestCase):
    def assemble(self, model, task="txt2img", **chains):
        _, _, arch, latent, _ = MODEL_MAP_CHECKPOINT[model]
        model_type = ARCHITECTURES_CONFIG["architectures"][arch]["model_type"]
        with mock.patch.dict(sys.modules, {
            "comfy_integration.nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={}),
            "imagegen_utils.app_utils": SimpleNamespace(ensure_file_downloaded=mock.Mock()),
        }):
            from core.workflow_assembler import WorkflowAssembler

            assembler = WorkflowAssembler(RECIPE, {"model_type": model_type, "task_type": task, "latent_type": latent})
            assembler._get_node_template = _node_template
            self.graph = assembler.assemble({
                "positive_prompt": "landscape", "negative_prompt": "blurry", "input_image": "source.png", **chains,
            })
        self.ids = assembler.node_map
        # 执行器仅运行 SaveImage 的上游节点，孤立节点即使已创建也不会生效。
        seen = set()
        pending = [self.ids["save_image"]]
        while pending:
            node_id = pending.pop()
            if node_id not in seen:
                seen.add(node_id)
                pending.extend(v[0] for v in self.graph[node_id]["inputs"].values() if isinstance(v, list))
        self.assertEqual(seen, set(self.graph))
        return self.graph[self.ids["ksampler"]]["inputs"]

    def source(self, link, kind, output=0):
        node_id, index = link
        self.assertEqual(index, output)
        self.assertEqual(self.graph[node_id]["class_type"], kind)
        return self.graph[node_id]["inputs"]

    def test_qwen_edit_keeps_regional_prompts_and_both_controlnet_outputs(self):
        for refs in ([], ["scene.png"], ["scene.png", "person.png"]):
            with self.subTest(refs=refs):
                sampler = self.assemble(QWEN_EDIT, lora_chain=[LORA], conditioning_chain=[REGION],
                                        controlnet_chain=[CONTROL], qwen_image_edit_chain=refs)
                positive, negative = sampler["positive"], sampler["negative"]
                if refs:
                    positive = self.source(positive, "FluxKontextMultiReferenceLatentMethod")["conditioning"]
                    negative = self.source(negative, "FluxKontextMultiReferenceLatentMethod")["conditioning"]
                control = self.source(positive, "ControlNetApplyAdvanced")
                self.assertIs(self.source(negative, "ControlNetApplyAdvanced", 1), control)
                self.assertEqual(self.source(control["image"], "LoadImage")["image"], CONTROL["image"])
                combined = self.source(control["positive"], "ConditioningCombine")
                area = self.source(combined["conditioning_2"], "ConditioningSetArea")
                region = self.source(area["conditioning"], "CLIPTextEncode")
                self.assertEqual(region["text"], REGION["prompt"])
                self.source(region["clip"], "LoraLoader", 1)
                for link in (combined["conditioning_1"], control["negative"]):
                    prompt = self.source(link, "TextEncodeQwenImageEditPlus")
                    self.assertEqual(prompt["clip"], region["clip"])
                    for i, filename in enumerate(refs, 1):
                        scale = self.source(prompt[f"image{i}"], "ImageScaleToTotalPixels")
                        self.assertEqual(self.source(scale["image"], "LoadImage")["image"], filename)
