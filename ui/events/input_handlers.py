"""任务、模型、运行方式和有效图片预览使用同一个输入上下文。"""

import gradio as gr

from core.execution_plan import available_run_modes
from core.reference_inputs import active_reference_groups, reference_choices, reference_image_role, reference_profile
from core.model_capabilities import enabled_chains_for_model
from ui.guidance import prompt_guidance, task_help


REFERENCE_COMPONENTS = {
    "reference_latent_data": "all_reference_latent_components_flat",
    "hidream_o1_reference_data": "all_hidream_o1_reference_components_flat",
    "joyai_reference_data": "all_joyai_reference_components_flat",
    "krea2_identity_edit_data": "all_krea2_identity_edit_components_flat",
    "krea2_reference_edit_data": "all_krea2_reference_edit_components_flat",
    "qwen_image_edit_data": "all_qwen_image_edit_components_flat",
    "boogu_edit_data": "all_boogu_edit_components_flat",
    "reference_image_data": "all_reference_image_components_flat",
}
ROLE_LABELS = {"auto": "模型默认用途（Krea 为身份参考）", "identity": "人物 / 身份参考", "style": "风格参考"}
RUN_LABELS = {"img2img": "开始重绘", "inpaint": "开始局部重绘", "outpaint": "开始扩图", "hires_fix": "开始高清修复"}


def input_context(task, model, mode, role, files=None, source=None, native=None):
    """纯状态计算，供事件和测试共用；不清空用户控件的图片或提示词。"""
    choices = available_run_modes(task, model)
    allowed = [value for _, value in choices]
    selected = mode if mode in allowed else (allowed[0] if allowed else "multi_reference")
    reference = selected == "multi_reference"
    independent = selected in {"multi_independent", "multi_model_grid"}
    pk = selected in {"model_pk", "multi_model_grid"}
    uses_files = reference or independent
    native_visible = task == "txt2img" and selected == "single"
    roles = reference_choices(model)
    selected_role = role if role in roles else "auto"
    info = roles.get(selected_role)
    groups = {}
    pictures = []
    if uses_files:
        pictures = [(getattr(value, "name", value), "") for value in (files or [])]
    elif task in {"img2img", "inpaint", "outpaint", "hires_fix"} and source is not None:
        pictures = [(source, "")]
    elif native_visible:
        groups = active_reference_groups({"model_display_name": model, **(native or {})})
        pictures = [(value, chain) for chain, values in groups.items() for value in values]

    chain = info['chain'] if reference and info else (next(iter(groups)) if len(groups) == 1 else None)
    role_names = {'scene': '场景', 'person': '人物', 'style': '风格样本', 'source_to_edit': '待编辑原图'}
    preview = [
        (value, f"输入 {i}（单独处理）" if independent else f"图{i} / img{i}" + (f" · {chain}" if chain else ""))
        for i, (value, chain) in enumerate(pictures, 1)
    ]
    if chain:
        preview = [(value, label + (' · ' + role_names[image_role] if image_role in role_names else ''))
                   for i, (value, label) in enumerate(preview, 1)
                   for image_role in [reference_image_role(chain, len(preview), i)]]
    if reference:
        hint = (
            f"**本次有效参考图：{len(pictures)} 张 / 上限 {info['max_images']} 张**。"
            "只使用本列表，按显示顺序编号；拖动可排序。下方旧槽位不参与。"
            if info else "**当前模型不支持参考图编辑 / 融合。** 请选用 Qwen-Image-Edit 等编辑模型；不会自动改用普通重绘。"
        )
        if info and len(pictures) > info["max_images"]:
            hint += " **已超限，请移除图片；不会静默丢图。**"
    elif independent:
        hint = f"**本次输入：{len(pictures)} 张**。逐张处理、共用提示词，不会让某张图参考其他图片。"
    else:
        hint = f"**本次有效主图 / 参考图：{len(pictures)} 张**。" + (
            "图片编号按预览为准，空槽位不编号。" if pictures else "没有参考图；需要编辑素材时选择“参考图编辑 / 融合”。"
        )
    if pk:
        hint += " 模型 PK 仅比较基础模型，忽略高级扩展 / VAE / PiD；Prompt、尺寸、种子共用。"
    elif any(name in enabled_chains_for_model(model) for name in ('controlnet', 'anima_controlnet_lllite', 'krea2_controlnet', 'diffsynth_controlnet')):
        hint += ' ControlNet 控制图单独生效，不计入这里的图N编号；上传前需按类型预处理。'
    if chain:
        profile = reference_profile(chain)
        hint += ' ' + profile.get('description', '')
        if chain == 'krea2_identity_edit':
            purposes = {'most_edits': '常规编辑', 'removals': '删除类任务'}
            presets = '；'.join(f"{item['model']} {purposes.get(item['purpose'], item['purpose'])}：{item['steps']}步/CFG {item['cfg']}"
                               for item in profile.get('recommended_presets', []))
            hint += f" 推荐输出≤{profile['recommended_max_megapixels']:g}MP。{presets}。专用LoRA自动加载，无需重复添加。"
    conflict = {'krea2_identity_edit', 'krea2_style_reference'} <= groups.keys()
    if conflict:
        hint += ' **身份与风格参考不能同时启用，请清空其中一组。**'
    prompt_role = ('identity' if chain == 'krea2_identity_edit' else 'style') if chain in {'krea2_identity_edit', 'krea2_style_reference'} else selected_role
    return {
        "mode": selected, "choices": choices, "role": selected_role, "roles": roles,
        "reference": reference, "independent": independent, "pk": pk,
        "files": uses_files, "native": native_visible, "preview": preview, "hint": hint,
        "can_run": (not reference or bool(info)) and not conflict,
        "prompt": prompt_guidance('reference' if groups else task, selected, model, prompt_role),
        "identity_options": not pk and (chain == 'krea2_identity_edit' or (native_visible and 'identity' in roles and not groups)),
        "pid_available": not pk and task in {'txt2img', 'reference'} and 'pid' in enabled_chains_for_model(model),
    }


def attach_input_events(prefix, components, demo):
    def component(name):
        return components[f"{name}_{prefix}"]

    native_lists = [(key, components.get(f"{name}_{prefix}", [])) for key, name in REFERENCE_COMPONENTS.items()]
    inputs = [component(name) for name in ("task_type", "base_model", "run_mode", "reference_role", "batch_images", "source_image", "inpaint_image_dict")]
    inputs.extend(value for _, values in native_lists for value in values)

    def update(task, model, mode, role, files, source, inpaint, *native_values):
        index = 0
        native = {}
        for key, values in native_lists:
            native[key] = list(native_values[index:index + len(values)])
            index += len(values)
        state = input_context(task, model, mode, role, files, (inpaint or {}).get("background") if task == "inpaint" else source, native)
        prompt = state["prompt"]
        mode_update = {"choices": state["choices"] or [("请选择支持参考图的模型", "multi_reference")]}
        if mode != state["mode"]:
            mode_update["value"] = state["mode"]
        role_update = {
            "choices": [(ROLE_LABELS[key], key) for key in state["roles"]] or [(ROLE_LABELS["auto"], "auto")],
            "visible": state["reference"],
        }
        if role != state["role"]:
            role_update["value"] = state["role"]
        return (
            task_help("reference" if state["reference"] else task),
            gr.update(visible=task in {"img2img", "outpaint", "hires_fix"} and not state["files"]),
            gr.update(label="源图片（图1 / img1）"),
            gr.update(visible=task == "inpaint"),
            gr.update(visible=task == "img2img"),
            gr.update(visible=task == "outpaint"),
            gr.update(visible=task == "hires_fix"),
            gr.update(visible=task == "txt2img" or state["reference"]),
            gr.update(value="开始编辑 / 融合" if state["reference"] else RUN_LABELS.get(task, "开始生成"), interactive=state["can_run"]),
            gr.update(**mode_update), gr.update(**role_update),
            gr.update(visible=state["pk"]), gr.update(visible=state["files"]),
            gr.update(visible=state["pk"]), gr.update(visible=state["native"]),
            gr.update(label=prompt["label"], placeholder=prompt["placeholder"]),
            prompt["help"], gr.update(samples=prompt["examples"]),
            state["hint"], gr.update(value=state["preview"], visible=bool(state["preview"])),
            gr.update(visible=state['identity_options']), gr.update(visible=state['pid_available']),
        )

    outputs = [component(name) for name in (
        "task_help", "source_panel", "source_image", "inpaint_panel", "img2img_panel",
        "outpaint_panel", "hires_panel", "size_panel", "run", "run_mode", "reference_role",
        "pk_models", "batch_images", "pk_model_defaults", "native_reference_panel",
        "prompt", "prompt_help", "prompt_examples", "input_hint", "input_preview",
        "krea_identity_options", "pid_accordion",
    )]
    gr.on(
        triggers=[value.change for value in inputs], fn=update, inputs=inputs, outputs=outputs,
        queue=False, show_progress="hidden", api_name=False, show_api=False,
    )
    demo.load(update, inputs, outputs, queue=False, show_progress="hidden", api_name=False, show_api=False)
    component("prompt_examples").click(
        lambda values: values[0], [component("prompt_examples")], [component("prompt")],
        queue=False, show_progress="hidden", api_name=False, show_api=False,
    )
