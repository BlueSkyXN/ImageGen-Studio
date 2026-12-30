"""Krea 风格 LoRA 的文本/图像编码；参考 latent 由已锁定的 ComfyUI 原生处理。"""

import math


def reference_size(width, height, max_pixels, snap=1):
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    return tuple(max(snap, round(value * scale / snap) * snap) for value in (width, height))


class TextEncodeKrea2OstrisEdit:
    """与 Ostris 编码节点的输入/输出兼容，导出工作流可使用原节点包。"""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"clip": ("CLIP",), "prompt": ("STRING", {"multiline": True})},
            "optional": {"vae": ("VAE",), **{f"image{i}": ("IMAGE",) for i in range(1, 4)}},
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "imagegen/krea2"

    def encode(self, clip, prompt, vae=None, image1=None, image2=None, image3=None):
        import comfy.utils
        import node_helpers
        from comfy.text_encoders.krea2 import KREA2_TEMPLATE

        images_vl, latents = [], []
        for image in (image1, image2, image3):
            if image is None:
                continue
            samples = image.movedim(-1, 1)

            def resized(max_pixels, snap=1):
                width, height = reference_size(samples.shape[3], samples.shape[2], max_pixels, snap)
                return comfy.utils.common_upscale(samples, width, height, "area", "disabled").movedim(1, -1)

            images_vl.append(resized(384 * 384))
            if vae is not None:
                latents.append(vae.encode(resized(1024 * 1024, 16)[:, :, :, :3]))

        markers = "".join(
            f"Picture {i}: <|vision_start|><|image_pad|><|vision_end|>"
            for i in range(1, len(images_vl) + 1)
        )
        tokens = clip.tokenize(markers + prompt, images=images_vl, llama_template=KREA2_TEMPLATE)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if latents:
            conditioning = node_helpers.conditioning_set_values(
                conditioning, {"reference_latents": latents}, append=True
            )
        return (conditioning,)
