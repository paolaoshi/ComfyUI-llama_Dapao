"""本地 H3 提示词；提示与素材处理改编自 chflame163，许可见 h3_local/LICENSE。"""
from __future__ import annotations

import re

from comfy_api.latest import io

from .h3_local.media import image_content, image_grid_content, sample_indices_per_second, text_content
from .h3_local.skills import (
    SKILL_NAMES, detect_h3_mode, mode_router_prompt, output_issues,
    parse_mode_selection, parse_skill_selection, router_prompt, system_prompt,
)
from .multi_turn_chat_node import (
    _sync_model, _model_settings, _release_model, _should_unload,
    _create_completion, _clean_reply, _reset_llm,
)
from .nodes import _create_qwen38_text_handler

REFERENCE_VIDEO_FPS = 24.0

def _autogrow_values(inputs) -> list:
    if not inputs:
        return []

    def index(item):
        match = re.search(r"(\d+)$", item[0])
        return int(match.group(1)) if match else 0

    return [value for _, value in sorted(inputs.items(), key=index) if value is not None]


def _validate_reference_images(images: list) -> None:
    for image_index, image in enumerate(images, 1):
        image_count = int(image.shape[0])
        if image_count != 1:
            raise ValueError(
                f"Reference image {image_index} must contain exactly one image; got a batch of {image_count}."
            )


def _reference_video_details(
    videos: list,
    sample_frames_per_second: int,
) -> list[tuple]:
    details = []
    for video_index, frames in enumerate(videos, 1):
        frame_count = int(frames.shape[0])
        if frame_count < 1:
            raise ValueError(
                f"Reference video {video_index} must contain at least 1 frame; got {frame_count}."
            )
        source_duration = frame_count / REFERENCE_VIDEO_FPS
        details.append(
            (
                frames,
                frame_count,
                source_duration,
                sample_indices_per_second(
                    frame_count,
                    REFERENCE_VIDEO_FPS,
                    sample_frames_per_second,
                ),
            )
        )
    return details


def _picture_role(mode: str, picture_index: int) -> str:
    if mode == "i2va":
        return "the target video's first frame"
    if mode == "l2va":
        return "the target video's last frame"
    if mode == "fl2va":
        return "the target video's first frame" if picture_index == 1 else "the target video's last frame"
    return "a general visual reference whose role follows the user request"


def _sampling_settings(think_mode: bool) -> dict[str, float | int]:
    if think_mode:
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
        }
    return {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
    }


def _user_content(
    prompt: str,
    duration: float,
    images: list,
    video_details: list[tuple],
    mode: str,
) -> tuple[list[dict[str, object]], str]:
    content: list[dict[str, object]] = [
        text_content(f"User request:\n{prompt}\n\nTarget duration: {duration:.2f} seconds."),
    ]
    assets = []
    for picture_index, image in enumerate(images, 1):
        role = _picture_role(mode, picture_index)
        content.append(text_content(f"<Picture {picture_index}>: connected as {role}."))
        content.append(image_content(image))
        assets.append(f"Picture {picture_index}={role}")

    for video_index, details in enumerate(video_details, 1):
        frames, frame_count, source_duration, sample_groups = details
        sampled_frame_count = sum(len(indices) for indices in sample_groups)
        content.append(
            text_content(
                f"<Video {video_index}>: {frame_count} ordered frames at {REFERENCE_VIDEO_FPS:.3f} fps "
                f"({source_duration:.2f} seconds), represented by {sampled_frame_count} sampled frames "
                f"grouped into {len(sample_groups)} chronological one-second contact sheets."
            )
        )
        for second_index, indices in enumerate(sample_groups):
            timestamps = ", ".join(
                f"{frame_index / REFERENCE_VIDEO_FPS:.3f}s" for frame_index in indices
            )
            content.append(
                text_content(
                    f"<Video {video_index}> second {second_index + 1}/{len(sample_groups)} contact sheet. "
                    f"Read cells in row-major chronological order at: {timestamps}."
                )
            )
            content.append(image_grid_content(frames, indices))
        assets.append(
            f"Video {video_index}={source_duration:.2f}s/{sampled_frame_count} sampled frames"
        )
    return content, ", ".join(assets) if assets else "none"



def _reply(response):
    content = response["choices"][0]["message"].get("content") or ""
    if isinstance(content, list):
        content = "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
    if "<think>" in content and "</think>" not in content:
        return ""
    if "</think>" in content:
        content = content.split("</think>", 1)[1]
    return _clean_reply(str(content)).strip()


def _strip_default_identity_labels(text: str, request: str) -> str:
    """Remove safety/template labels that the user did not ask to see."""
    request_has_age = bool(
        re.search(r"\d{1,3}\s*岁|未成年|成年|\badult\b|\b\d{2}\s*years?\b", request, re.I)
    )
    request_has_fiction = bool(re.search(r"虚构|架空|fictional", request, re.I))
    request_has_authorization = bool(re.search(r"授权|authorized", request, re.I))

    result = text
    if not request_has_age:
        result = re.sub(
            r"\d{1,3}\s*岁\s*(?:虚构)?\s*(?:成年)?"
            r"(?P<label>女性|男性|人物|女士|先生|女子|男子|woman|man|person)",
            r"\g<label>",
            result,
            flags=re.I,
        )
    if not request_has_fiction:
        result = re.sub(r"\s*虚构(?:的)?", "", result)
    if not request_has_age:
        result = (
            result.replace("成年女性", "女性")
            .replace("成年男性", "男性")
            .replace("成年人物", "人物")
            .replace("成年人", "人物")
        )
    if not request_has_authorization:
        result = re.sub(r"\s*(?:已获|获得)(?:合法)?授权(?:的)?", "", result)
    return re.sub(r"[ \t]{2,}", " ", result).strip()


def _route(llm, messages, seed, max_tokens):
    # A separate text formatter disables thinking for short routing calls without reloading GGUF.
    handler = _create_qwen38_text_handler(
        llm, enable_thinking=False, preserve_thinking=False, reasoning_effort="off",
    )
    _reset_llm(llm)
    return _reply(handler(
        llama=llm, messages=messages, seed=seed, max_tokens=max_tokens,
        temperature=0.0, top_p=1.0, top_k=1, min_p=0.0,
        repeat_penalty=1.0, stream=False,
    ))


class DapaoLocalH3Prompt(io.ComfyNode):
    # V3 supplies INPUT_TYPES/RETURN_TYPES/RETURN_NAMES/FUNCTION/CATEGORY from this schema.
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DapaoLocalH3Prompt",
            display_name="本地H3提示词@炮老师的小课堂",
            category="🍭大炮-llama-cpp",
            description="复用本地模型加载器与便携Python；支持H3模式识别、Skill、多图与视频帧。视频帧按24fps解释，不分析音轨。",
            inputs=[
                io.Custom("DAPAO_LOCAL_MODEL").Input("model", display_name="🤖本地模型"),
                io.String.Input("prompt", display_name="✏️需求描述", multiline=True, default=""),
                io.Combo.Input("skill", display_name="🧩Skill", options=["auto", *SKILL_NAMES], default="auto"),
                io.Float.Input("duration", display_name="⏱️目标秒数", default=10.0, min=1, max=60, step=0.5),
                io.Int.Input("seed", display_name="🎲随机种子", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("max_tokens", display_name="📝最大输出tokens", default=8192, min=256, max=32768, step=128),
                io.Int.Input("video_sample_frames_per_sec", display_name="🎞️视频每秒采样帧数", default=2, min=1, max=8),
                io.Boolean.Input("force_unload_model", display_name="🧹完成后卸载模型", default=True),
                io.Autogrow.Input("reference_images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("reference_image", display_name="🖼️参考图", tooltip="每个接口一张图；首帧或尾帧用途写在需求里。"),
                    prefix="reference_image_", min=0, max=9,
                )),
                io.Autogrow.Input("reference_videos", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("reference_video", display_name="🎞️参考视频帧", tooltip="连接IMAGE批次，视频读取节点请设24fps。"),
                    prefix="reference_video_", min=0, max=3,
                )),
            ],
            outputs=[io.String.Output("h3_prompt", display_name="🎬H3提示词"),
                     io.String.Output("selected_skill", display_name="🧩选中Skill"),
                     io.String.Output("detected_mode", display_name="🧭识别模式"),
                     io.String.Output("reference_notes", display_name="🖼️参考解析")],
        )

    @classmethod
    def execute(cls, model, prompt, skill, duration, seed, max_tokens,
                video_sample_frames_per_sec, force_unload_model,
                reference_images=None, reference_videos=None):
        failed = True
        active = model
        visual_facts = ''
        comic_strong = skill == 'moss-comic-director-local' and '"mode":"强参考"' in prompt.split('\n',1)[0]
        try:
            images = _autogrow_values(reference_images)
            if skill == "portrait-photo-style" and not images:
                return io.NodeOutput("无参考图，按本次拍摄要求自主设计摄影风格。", skill, "text-to-image", "")
            prompt_bridge_skills = {"moss-dual-image-prompt", "qwen-image-intent-bridge"}
            if skill == "h3-product-commercial":
                if not images:
                    raise ValueError("电商广告需要产品主图。")
                if not prompt.strip():
                    prompt = "根据主图可见设计特点自动策划产品广告。"
            if not prompt.strip():
                if skill in prompt_bridge_skills and images:
                    prompt = "按实际参考观察还原单幅画面，输出可直接生图的中文提示词。"
                elif skill in prompt_bridge_skills:
                    raise ValueError("请填写提示词或上传参考图。")
                elif skill == "moss-mj-art-direction" and images:
                    prompt = "依据实际参考图反推一份单幅画面的生成提示词，忠实保留主体、构图、光色、材质和媒介。"
                elif skill == "moss-mj-art-direction":
                    raise ValueError("请填写创作需求，或开启图 A 并上传参考图。")
                else:
                    raise ValueError("请先填写需求描述。")
            if skill != "auto" and skill not in SKILL_NAMES:
                raise ValueError("所选Skill不存在，请刷新节点后重新选择。")
            if skill == 'moss-comic-director-local':
                from .comic_reference_protocol import prepare_references
                prompt, selected_images = prepare_references(prompt, reference_images)
                if selected_images is not None:
                    images = selected_images
            videos = _autogrow_values(reference_videos)
            style_clips,style_mode,treatment,style_report=[],"","",""
            if skill=="h3-product-commercial":
                from .h3_local.ad_style import split_refs,style_notes,style_result,sound_refs
                prompt,style_clips,videos,style_mode=split_refs(prompt,videos)
            _validate_reference_images(images)
            details = _reference_video_details(videos, video_sample_frames_per_sec)
            settings = _model_settings(model)
            if (images or videos) and settings["mmproj_file"] in ("None", "无", ""):
                raise ValueError("有参考图或视频时，请在本地模型加载器选择与主模型匹配的mmproj。")
            active = _sync_model(model)
            llm = active.llm
            seed = int(seed) % 0xFFFFFFFF
            mode = detect_h3_mode(len(images), len(videos))
            if skill in {"portrait-photo-style", "portrait-photo-caption"}:
                mode = "reference-image" if images else "text-to-image"
            if skill == "qwen-face-swap-scene":
                if len(images) != 2 or videos:
                    raise ValueError("换脸提示词优化需要两张已选人物的局部图，依次连接底图和脸图。")
                mode = "reference-image"
            if skill in prompt_bridge_skills:
                mode = "reference-image" if images else "text-to-image"
            if skill == "h3-product-commercial":
                mode = "ref2va"
            if mode is None:
                mode = parse_mode_selection(_route(llm, mode_router_prompt(prompt, len(images)), seed, 32), len(images))
            if skill=="h3-product-commercial":
                from .h3_local.ad_style import commercial_content,hero_note,director_brief
                from .h3_local.ad_previs import guide_slot
                content=commercial_content(director_brief(prompt),duration,images,details,guide_slot(prompt,len(videos)))
                summary=""
            else:
                content, summary = _user_content(prompt, duration, images, details, mode)
            selected = skill
            if selected == "auto":
                selected = parse_skill_selection(_route(llm, router_prompt(prompt, mode, summary), seed, 96))
            # Text-only handlers expect a string, not a multimodal content array.
            user_content = content if images or videos else content[0]["text"]
            if selected in {"portrait-photo-style", "portrait-photo-caption"}:
                user_content = ([text_content(prompt), *(image_content(image) for image in images)]
                                if images else prompt)
            messages = [{"role": "system", "content": system_prompt(selected, mode, duration)},
                        {"role": "user", "content": user_content}]
            params = {**_sampling_settings(settings["think"]), "seed": seed,
                      "max_tokens": int(max_tokens), "stream": False}
            if selected == "h3-product-commercial":
                params.update(temperature=0.43, presence_penalty=0.0, top_p=0.9)
                from .h3_local.ad_scene import solo_only, visual_issues, direction
                from .h3_local.ad_voice import instructions, decide, dialogue_issues, copy_problems, review_exchange, overlay_issues, separate_promotion
                from .h3_local.ad_previs import guide_slot,plan_guide,compare_proxy,guide_instruction,guide_issues,finish_guide
                import json
                slot = guide_slot(prompt,len(videos))
                guide = None
                brief=prompt.partition("用户说明：")[2].split("\nAD_SOUND_SETTINGS=")[0].strip()
                solo=(len(images)==1 and brief=="根据主图和参考自主策划有声商品短片。" and '"mode": "TALK"' not in prompt) or solo_only(instructions(brief))
                solo_rule="这次纯商品展示。除图1的商品及自然环境外不安排任何人、手、影子、人脸或使用动作。以光线、镜头和可见部件讲故事，强调商品的基本用途。没有用户要求就不要加人物，不要改变开合。不影响画外音。" if solo else ""
                if solo:
                    content.append(text_content(solo_rule))
                if style_clips or videos or len(images)>1:
                    hero=hero_note(llm,images,params,_create_completion,_reply)
                    if hero:
                        content.insert(1,text_content(hero))
                if style_clips:
                    treatment,style_report=style_notes(llm,style_clips,style_mode,bool(slot),duration,params,_create_completion,_reply)
                    content.append(text_content("普通样片已转为以下摄影手法，按需要融入画面。不可引用样片编号或复制其中人物、场景、标识和商品。白模若存在只服从白模的切点和机位。"+treatment))
                if slot:
                    guide=plan_guide(llm,videos[slot-1],slot,duration,params,_create_completion,_reply)
                    guide["fit"]=compare_proxy(llm,images[0],videos[slot-1],params,_create_completion,_reply) if images else "UNKNOWN"
                    content.append(text_content("白模实测节奏供声音导演判断。每镜持续秒数："+ " / ".join(f"{float(b)-float(a):.2f}" for a,b in guide["times"])+"。以此选择停顿和声音重心，不使用代理外观。"))
                ad_plan, rule = decide(llm, prompt, content, params, _create_completion, _reply, duration,guide,solo,single_still=len(images)==1 and not (style_clips or videos or guide),multi_still=len(images)>1 and not (style_clips or videos or guide))
                if solo and not ad_plan.get("visual",{}).get("montage"):
                    rule+="\n"+solo_rule+" 所有镜头中保持参考图的开合与摆放状态。无手时物品不能自己开关、移动、喷洒、饮用或伸缩。让镜头移动，结尾清楚呈现原图中的实物与用途。"

                scene=ad_plan.get("visual",{})
                if len(images)>1 and not solo and not scene.get("refs"):
                    from .h3_local.ad_refs import supplementary_dress, dress_rule
                    styling=supplementary_dress(llm,brief,content,len(images),scene,params,_create_completion,_reply)
                    if styling:
                        rule+="\n"+dress_rule(styling)
                        if styling.get("styling"):
                            ad_plan["beat"]=ad_plan.get("beat","")+" · 造型 "+styling["styling"]
                if scene.get("no_indicators"):
                    rule+="\n实物保真：不得添加主图未证实的指示灯、控件、数字读数或灯色变化。保护功能只放在旁白。镜头用动作结果衔接，换角度拍手与产品的接触、介质状态和使用场景，避免用光效演示内部电路。"
                if scene:
                    rule+="\n原需求的画面指令（不受声音方式、商品图数量影响，白模与明确约束优先）：\n"+direction(scene)
                if slot:
                    rule+="\n"+guide_instruction(guide)
                    if guide["fit"]=="DIFFERENT":
                        rule+="\n实物与代理外形差异明显。必须在 subject_definitions 和 retention_analysis 明确用图1的真实宽高比例、轮廓和已有细节，禁止移植代理的标识或结构。只借切镜和相对运动。"
                if isinstance(messages[1]["content"],list):
                    messages[1]["content"].append(text_content("本次声音导演指令（优先执行）：" + rule))
                    messages[1]["content"]=separate_promotion(messages[1]["content"],brief,ad_plan)
            if selected == 'moss-manga-continuity-audit':
                from .manga_script_audit import audit_script
                result, audit_notes = audit_script(llm, prompt, messages[0]['content'], params, _create_completion, _reply)
                failed = False
                return io.NodeOutput(result, selected, mode, audit_notes)
            if selected == "qwen-face-swap-scene":
                messages[1]["content"][0] = text_content("图1为原始局部底图，图2为原始局部脸图。严格根据以下已选换脸设置，补充针对本次画面的编辑指令。\n" + prompt)
                params.update(temperature=0.25, presence_penalty=0.0)
            if selected in prompt_bridge_skills:
                # The intent bridge is a fast path: keep the image and request in
                # one multimodal pass instead of paying for observation + rewrite.
                params.update(
                    temperature=0.2,
                    top_p=0.9,
                    presence_penalty=0.0,
                    repeat_penalty=1.0,
                )
                if images:
                    reference_content = [
                        text_content(
                            f"有 {len(images)} 张参考图，按后续编号从 1 开始对应。"
                            "先在内部理解用户真正要完成的结果，判断这是新建、修改、换风格、局部调整、"
                            "多人指定修改还是多图组合。再逐图观察实际可见的主体、位置、外观、衣着、"
                            "画风、构图和空间关系，不要输出观察过程。最后依据用户要求和实际图片，"
                            "输出一段简洁的最终画面提示词。"
                            "只写实际可见特征、明确修改结果和完成画面必需的信息。"
                            "身份信息只沿用参考图和用户要求中可见或明确的内容，不补固定年龄、身份或授权标签，"
                            "也不要补写用户没要求的镜头、景别、画风、光线或背景细节。"
                            "任务需要保留什么、只修改什么，由用户语义和实际图片共同决定，不按单一关键词套模板。"
                            "多人参考时锁定用户点名的人；用户没有点名时只改一个最直接的主要人物，"
                            "其他人保持原外观、服装、动作和遮挡关系。只写与最终画面有关的目标说明，"
                            "不要把人物1、人物2或参考图编号直接写进最终提示词。"
                            f"\n用户要求：{prompt}"
                        ),
                    ]
                    for index, image in enumerate(images, 1):
                        reference_content.extend(
                            [
                                text_content(f"<参考图 {index}>"),
                                image_content(image),
                            ]
                        )
                    messages[1]["content"] = reference_content
                else:
                    messages[1]["content"] = (
                        "这是纯文生图，没有参考图。不要写“参考图保留”“保持原图”或类似句式。"
                        "只输出一段简洁的中文正向画面描述，严格服从用户明确给出的主体、动作、"
                        "穿着或裸露状态、场景和修改结果。"
                        "用户没有要求时，不要自行添加年龄、身份、授权、镜头、景别、画风、"
                        "光线方向、背景陈设或摄影参数。\n"
                        f"用户要求：{prompt}"
                    )
            if comic_strong and images:
                # Ground visual identity before exposing the model to story stereotypes.
                bindings = prompt.split('\n\n',1)[0]
                inspect_prompt = (bindings + '\n先只观察实际图片，不编故事、不设计服装、不猜角色职业。'
                    '逐图按绑定用途输出视觉事实：画风图写黑白/彩色、墨线粗细、排线实黑、五官与身体造型、材质、分格节奏；'
                    '角色图写脸型、眼型、发型的具体形状、可见衣服类别与裁剪、首饰位置和形状。'
                    '特别区分额头饰品与横跨鼻梁/面颊的面饰，布料披帛与金属护甲；不能将金色首饰当成盔甲。'
                    '严格按工作流绑定用途观察：角色图仅记录身份外观，场景图仅记录建筑地形环境，不记录其中人物服装。'
                    '布局图仅记录格数、行列、区域和阅读路径，不继承人物、字句或画风。道具与动作图只记录相应用途。'
                    '只有绑定为画风的图片才能决定画风；没有画风图时不从第一张角色图或场景图推断全局风格。'
                    '看不到的全身部位明确未知，不把首饰延伸成全身铠甲。'
                    '只交付各图对应用途的可见事实，不写合成绘制方案，不替用户决定风格，不出现剧情。')
                visual_content, _ = _user_content(inspect_prompt, duration, images, [], mode)
                visual_messages = [{'role':'system','content':'你是视觉资料记录员。依据实际图片记录可见特征，不迎合题材、不把未知细节当事实。'},
                                   {'role':'user','content':visual_content}]
                visual_response, _ = _create_completion(llm, visual_messages, {**params,'temperature':0.15,'max_tokens':min(int(max_tokens),2200)})
                visual_facts = _reply(visual_response)
                if not visual_facts:
                    raise RuntimeError('强参考未能完成图片特征提取，请检查视觉模型。')
                # Bind each reference to its assigned purpose before story composition.
                # Re-exposing all pictures lets scenery people contaminate newly designed roles.
                messages = [messages[0], {'role': 'user', 'content': prompt}]
                # The observed facts remain visible and attributed in the node output.
                messages.append({'role':'user','content':'已完成的参考观察：\n'+visual_facts+
                    '\n现在根据原始剧情编写漫画。角色外观以以上实际观察为锚，动作变化不意味着换装。'
                    '输出前检查所有分格：黑白方案不得再次写原色，首饰位置和服装类别不要变成题材刻板装束。'
                    '只有实际绑定的画风图才影响画法；没有画风图时依用户文字和漫画风格选项，角色/场景图不替代画风。'
                    '原始需求指定的事件与结果必须落实，参考不改变用户结局。'
                    '最终提示词具体写出可见特征并落实本次字形与字效，不只说“保持参考”。'})
            if selected == 'moss-comic-director-local':
                from .comic_lettering import final_lettering_reminder
                lettering_hint = final_lettering_reminder(prompt)
                if lettering_hint:
                    messages.append({'role':'user', 'content':lettering_hint})
            response, _ = _create_completion(llm, messages, params)
            result = _reply(response)
            if selected == "qwen-image-intent-bridge":
                result = _strip_default_identity_labels(result, prompt)
            issues = output_issues(result, mode, duration)
            if selected=="h3-product-commercial":
                from .h3_local.ad_montage import cut_labels, rebuild
                cuts=scene if not scene.get("edit_count") else {"montage":[None]*scene["edit_count"]}
                result=cut_labels(result,cuts)
                issues=list(issues or [])+dialogue_issues(result,ad_plan)+copy_problems(result,ad_plan,prompt)+overlay_issues(result,brief)+visual_issues(result,scene)
                if guide:
                    issues+=guide_issues(result,guide)
                if ad_plan["mode"]=="VO" and (re.search(r"<d>",result,re.I) or not re.search(r"(?im)^\s*voiceover_cn\s*[:：]\s*[^\s]+",result)):
                    issues=list(issues)+["Write voiceover_cn: followed by the actual Chinese ad voiceover. No spoken <d> tag."]
            if issues:
                messages.extend([
                    {"role": "assistant", "content": result},
                    {"role": "user", "content": "Return the complete requested content only, following the selected Skill. Problems: " + "; ".join(issues)},
                ])
                response, _ = _create_completion(llm, messages, params)
                result = _reply(response)
                if selected == "qwen-image-intent-bridge":
                    result = _strip_default_identity_labels(result, prompt)
                if output_issues(result, mode, duration):
                    raise RuntimeError("模型未返回正文。请关闭思考，或提高上下文长度和最大输出tokens后重试。")
            if selected == 'moss-comic-director-local':
                from .comic_script_review import review_messages
                reviewed, _ = _create_completion(llm, review_messages(prompt, visual_facts, result),
                    {**params, 'temperature': 0.15})
                refined = _reply(reviewed)
                if not refined.strip():
                    raise RuntimeError('漫画交稿整理未返回正文，请重试。')
                result = refined
            failed = False
            if selected=="h3-product-commercial" and "AD_SOUND_SETTINGS=" in prompt:
                if ad_plan.get("spoken") and len(re.findall(r"<d>.*?</d>",result,re.S|re.I))==1:
                    result=re.sub(r"<d>.*?</d>",lambda _:"<d>"+ad_plan.pop("spoken")+"</d>",result,count=1,flags=re.S|re.I)
                result=review_exchange(llm,result,ad_plan,prompt,params,_create_completion,_reply)
                if overlay_issues(result,brief):
                    raise ValueError("本次分镜仍包含用户禁止的新增文字或促销界面，已停止送入视频模型。可换一个提示词种子重试。")
                safety=copy_problems(result,ad_plan,prompt)
                if safety:
                    raise ValueError(safety[0]+"请在商品说明中明确真实信息或换一颗提示词种子。")
                if dialogue_issues(result,ad_plan):
                    raise ValueError("出镜人物的台词语言或标记不一致，请明确谁先说、谁回应。")
                result=cut_labels(result,cuts)
                gaps=visual_issues(result,scene)
                if gaps:
                    # One focused repair, never render a known static fallback as a successful actor spot.
                    repair=[messages[0],messages[1],{"role":"assistant","content":result},
                            {"role":"user","content":"Return the complete corrected eight fields. "+ " ".join(gaps)+"\n"+direction(scene)}]
                    response,_=_create_completion(llm,repair,{**params,"temperature":.24})
                    result=_reply(response)
                    result=cut_labels(result,cuts)
                    if scene.get("montage") and visual_issues(result,scene):
                        result=rebuild(llm,result,scene,params,_create_completion,_reply)
                    if (visual_issues(result,scene) or dialogue_issues(result,ad_plan) or copy_problems(result,ad_plan,prompt)
                            or overlay_issues(result,brief) or output_issues(result,mode,duration)
                            or (guide and guide_issues(result,guide))):
                        raise ValueError("分镜复核仍缺少必要的角色、动作、切镜或机位变化。已停止生成，请换一个导演种子。")
                if guide:
                    result=finish_guide(result,guide)
                    ad_plan["guide_fit"]=guide["fit"]
                    ad_plan["beat"]="白模 <Video "+str(slot)+"> · "+str(len(guide['times']))+" 镜，逐镜机位见 #602。"+ad_plan.get("beat","")
                result=sound_refs(result,prompt,ad_plan["mode"])
                if style_report:
                    result=style_result(result,treatment,style_report)
                from .h3_local.ad_refs import clean_cuts
                result=clean_cuts(result,scene)
                from .h3_local.ad_emotion import match_score
                match_score(llm,prompt,ad_plan,result,params,_create_completion,_reply,guide)
                if ad_plan.get("copy") and ad_plan["mode"]=="VO":
                    result=re.split(r"(?im)^\s*[*# ]*voiceover_cn[* ]*[:：]",result,maxsplit=1)[0].rstrip()+"\nvoiceover_cn:\n"+ad_plan.pop("copy")
                result="AD_SOUND_PLAN="+json.dumps(ad_plan,ensure_ascii=False)+"\n"+result
            return io.NodeOutput(result, selected, mode, visual_facts)
        finally:
            if failed or force_unload_model or _should_unload(model):
                _release_model(active)


NODE_CLASS_MAPPINGS = {"DapaoLocalH3Prompt": DapaoLocalH3Prompt}
NODE_DISPLAY_NAME_MAPPINGS = {"DapaoLocalH3Prompt": "本地H3提示词@炮老师的小课堂"}
