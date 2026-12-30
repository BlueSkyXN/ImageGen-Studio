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
    if kind == "FluxGuidance":
        inputs["guidance"] = None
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

    def test_flux1_and_hidream_loras_chain_model_and_all_prompt_encoders(self):
        second = {"lora_name": "second.safetensors", "strength_model": 0.4, "strength_clip": 0.4}
        for model, (_, _, arch, _, _) in MODEL_MAP_CHECKPOINT.items():
            if arch not in {"FLUX.1", "HiDream-I1"}:
                continue
            for task in ("txt2img", "img2img"):
                with self.subTest(model=model, task=task):
                    extra = {}
                    if arch == "FLUX.1":
                        extra = {"controlnet_chain": [CONTROL],
                                 "flux1_ipadapter_chain": [{"image": "style.png", "weight": 0.5}]}
                    sampler = self.assemble(model, task, lora_chain=[LORA, second], conditioning_chain=[REGION], **extra)
                    wrapper = "ApplyIPAdapterFlux" if arch == "FLUX.1" else "ModelSamplingSD3"
                    model_link = self.source(sampler["model"], wrapper)["model"]
                    clip_link = [model_link[0], 1]
                    prompts = [n["inputs"] for n in self.graph.values() if n["class_type"] == "CLIPTextEncode"]
                    self.assertCountEqual([p["text"] for p in prompts], ["landscape", "blurry", "flowers"])
                    for prompt in prompts:
                        self.assertEqual(prompt["clip"], clip_link)
                    for expected in (second, LORA):
                        loader = self.source(model_link, "LoraLoader")
                        self.assertIs(self.source(clip_link, "LoraLoader", 1), loader)
                        self.assertEqual({key: loader[key] for key in expected}, expected)
                        model_link, clip_link = loader["model"], loader["clip"]
                    self.assertEqual(model_link, [self.ids["unet_loader"], 0])
                    self.assertEqual(clip_link, [self.ids["clip_loader"], 0])
                    if task == "img2img":
                        latent = self.source(sampler["latent_image"], "RepeatLatentBatch")
                        encoded = self.source(latent["samples"], "VAEEncode")
                        self.assertEqual(self.source(encoded["pixels"], "LoadImage")["image"], "source.png")

    def test_flux2_and_z_image_regions_keep_references_controls_and_lora(self):
        for model, (_, _, arch, _, _) in MODEL_MAP_CHECKPOINT.items():
            if arch not in {"FLUX.2", "FLUX.2-KV", "Z-Image"}:
                continue
            for task in ("txt2img", "img2img"):
                with self.subTest(model=model, task=task):
                    extra = {}
                    if arch == "Z-Image":
                        extra["diffsynth_controlnet_chain"] = [CONTROL]
                    elif task == "txt2img":
                        extra["reference_latent_chain"] = ["scene.png"]
                    sampler = self.assemble(model, task, lora_chain=[LORA], conditioning_chain=[REGION], **extra)
                    combined = self.source(sampler["positive"], "ConditioningCombine")
                    area = self.source(combined["conditioning_2"], "ConditioningSetArea")
                    encoded = self.source(area["conditioning"], "CLIPTextEncode")
                    self.assertEqual(encoded["text"], REGION["prompt"])
                    for key in ("x", "y", "width", "height", "strength"):
                        self.assertEqual(area[key], REGION[key])
                    positive, negative = combined["conditioning_1"], sampler["negative"]
                    if "reference_latent_chain" in extra:
                        pos_ref = self.source(positive, "ReferenceLatent")
                        neg_ref = self.source(negative, "ReferenceLatent")
                        self.assertEqual(pos_ref["latent"], neg_ref["latent"])
                        positive, negative = pos_ref["conditioning"], neg_ref["conditioning"]
                    self.assertEqual(positive, [self.ids["pos_prompt"], 0])
                    self.assertEqual(negative, [self.ids["neg_prompt"], 0])
                    model_link = sampler["model"]
                    if arch == "FLUX.2-KV":
                        model_link = self.source(model_link, "FluxKVCache")["model"]
                    elif arch == "Z-Image":
                        patch = self.source(model_link, "ModelSamplingAuraFlow")["model"]
                        control = self.source(patch, "QwenImageDiffsynthControlnet")
                        self.assertEqual(self.source(control["image"], "LoadImage")["image"], CONTROL["image"])
                        model_link = control["model"]
                    self.assertIs(self.source(model_link, "LoraLoader"), self.source(encoded["clip"], "LoraLoader", 1))

    def test_regions_use_declared_positive_guidance_and_leave_negative_unchanged(self):
        for model in ("flux1-krea-dev", "meituan-longcat/LongCat-Image", "circlestone-labs/Anima-Turbo-v1.0"):
            with self.subTest(model=model):
                sampler = self.assemble(model, conditioning_chain=[REGION], guidance=6.5)
                positive, negative = sampler["positive"], sampler["negative"]
                if model == "flux1-krea-dev":
                    guidance = self.source(positive, "FluxGuidance")
                    self.assertEqual(guidance["guidance"], 6.5)
                    positive = guidance["conditioning"]
                elif model == "meituan-longcat/LongCat-Image":
                    self.assertEqual(positive, [self.ids["flux_guidance_pos"], 0])
                    self.assertEqual(negative, [self.ids["flux_guidance_neg"], 0])
                    positive = self.source(positive, "FluxGuidance")["conditioning"]
                    negative = self.source(negative, "FluxGuidance")["conditioning"]
                combined = self.source(positive, "ConditioningCombine")
                self.assertEqual(combined["conditioning_1"], [self.ids["pos_prompt"], 0])
                self.source(combined["conditioning_2"], "ConditioningSetArea")
                self.assertEqual(negative, [self.ids["neg_prompt"], 0])
