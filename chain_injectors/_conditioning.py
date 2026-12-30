"""从当前编码链取连接与文本，保留 LoRA 和编辑节点的改写。"""


def prompt_text(assembler, node_name, value_key):
    node_id = assembler.node_map.get(node_name)
    inputs = assembler.workflow.get(node_id, {}).get("inputs", {})
    for key in ("text", "prompt"):
        if key in inputs and isinstance(inputs[key], str):
            return inputs[key]
    return getattr(assembler, "ui_values", {}).get(value_key, "") or ""


def prompt_clip(assembler, node_name, loader_name="clip_loader", output_index=0):
    node_id = assembler.node_map.get(node_name)
    connection = assembler.workflow.get(node_id, {}).get("inputs", {}).get("clip")
    if connection is not None:
        return connection
    if loader_name in assembler.node_map:
        return [assembler.node_map[loader_name], output_index]
    return None
