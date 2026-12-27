"""Qwen4 GGUF discovery and input normalization shared by the local nodes."""
import os
import re

import folder_paths

from .gguf_layers import get_gguf_metadata, get_gguf_model_info

FAMILY = "Qwen4-VL"
HANDLER = "Qwen4"
AUTO = "自动匹配（Qwen4）"
EFFORT = "🧠Qwen4推理强度"
EFFORTS = {"关闭": "off", "低": "low", "高": "high", "极高": "xhigh"}
NO_PROJECTION = (None, "无", "None", "")
_SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.I)


def effort_input():
    return (list(EFFORTS), {"default": "高", "tooltip": "仅 Qwen4 生效。思考开关关闭时始终不思考。"})


def effort(value, enabled):
    if not enabled:
        return "off"
    normalized = EFFORTS.get(value, value)
    if normalized not in EFFORTS.values():
        raise ValueError(f"未知 Qwen4 推理强度 {value}，可选关闭、低、高、极高。")
    return normalized


def final_answer(content):
    # The generation prompt already contains <think>. A short token budget may
    # leave only the unfinished reasoning, which must never become a prompt.
    _, separator, answer = (content or "").partition("</think>")
    if not separator or not answer.strip():
        raise ValueError("Qwen4 尚未输出最终回答。请关闭思考、降低推理强度或增加最大输出 token。")
    return answer.strip()


def is_qwen4(filename):
    return bool(re.search(r"qwen[-_ ]?4(?!\d)", os.path.basename(filename), re.I))


def model_choices(files, none="None"):
    models, projections = [], [none]
    for name in files:
        base = os.path.basename(name).lower()
        if "mmproj" in base:
            projections.append(name)
            continue
        shard = _SPLIT.match(base)
        if shard and shard[2] != "00001":
            continue
        if re.match(r"(?:mtp|ple|imatrix|engram)(?:[-_.]|$)", base):
            continue
        models.append(name)
    return models, projections + [AUTO]


def shards(path):
    """llama.cpp opens all siblings automatically from the first shard."""
    match = _SPLIT.match(path)
    if not match:
        return [path]
    prefix, index, total, suffix = match.groups()
    if index != "00001" or int(total) == 0:
        raise ValueError("分片模型请选择 00001 起始文件，并将全部分片放在同一目录。")
    paths = [f"{prefix}-{i:05d}-of-{total}{suffix}" for i in range(1, int(total) + 1)]
    for item in paths:
        if not os.path.isfile(item) or not os.path.getsize(item):
            raise ValueError(f"GGUF 分片缺失或为空：{os.path.basename(item)}，请把全部分片放在同一目录。")
    return paths


def _path(name):
    path = folder_paths.get_full_path("LLM", name)
    if not path:
        raise ValueError(f"找不到文件 {name}，请刷新模型列表并检查 models/LLM。")
    return path


def _name(path):
    return str(get_gguf_metadata(path, {"general.name"}).get("general.name", "")).casefold()


def _match_projection(model_file):
    model_path = _path(model_file)
    model_name = _name(model_path)
    same_dir, same_model = [], []
    for candidate in folder_paths.get_filename_list("LLM"):
        if "mmproj" not in os.path.basename(candidate).lower() or not candidate.lower().endswith(".gguf"):
            continue
        local = os.path.dirname(candidate) == os.path.dirname(model_file)
        if not (local or is_qwen4(candidate)):
            continue
        path = _path(candidate)
        name = _name(path)
        if model_name and name == model_name:
            same_model.append(candidate)
        elif local and (is_qwen4(candidate) or is_qwen4(name)):
            same_dir.append(candidate)
    matches = same_model or same_dir
    if len(matches) != 1:
        reason = "找到多个候选" if matches else "没有找到配套文件"
        raise ValueError(f"Qwen4 自动匹配视觉投影时{reason}。请手动选择同版 mmproj，纯文字可选“无”或 None。")
    return matches[0]


def resolve(model_file, handler, projection, *, images=False):
    """Auto-route a named Qwen4 GGUF, never replace a manually chosen mmproj."""
    if is_qwen4(model_file):
        handler = HANDLER
    if projection == AUTO:
        if handler != HANDLER:
            raise ValueError("自动匹配仅适用于 Qwen4，请为当前模型选择对应的 mmproj。")
        projection = _match_projection(model_file)
    if handler == HANDLER and images and projection in NO_PROJECTION:
        raise ValueError("Qwen4 收到了图片或视频，请将视觉投影 mmproj 设为“自动匹配（Qwen4）”或手动选择配套文件。")
    return handler, projection


def validate(model_path, projection_path):
    info = get_gguf_model_info(model_path)
    if info["architecture"] != "qwen4exp":
        raise ValueError(f"Qwen4 主模型应为 qwen4exp 架构，当前为 {info['architecture']}，请检查文件和模型系列。")
    if not projection_path:
        return
    proj = get_gguf_model_info(projection_path)
    label = _name(projection_path)
    if (proj["architecture"] != "clip" or not proj["dimension"]
            or re.search(r"qwen[-_ ]?[23]", label + " " + os.path.basename(projection_path), re.I)):
        raise ValueError("Qwen4 需要配套的视觉投影 mmproj，不能使用旧版千问的投影或其他主模型。")
    if info["dimension"] != proj["dimension"]:
        raise ValueError(f"Qwen4 主模型与 mmproj 维度不匹配（{info['dimension']} / {proj['dimension']}），请选同版投影。")
