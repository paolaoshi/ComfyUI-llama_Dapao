"""Separate on-screen performance requirements from narration and physical reference count."""
from pathlib import Path
import json
import re
from .ad_pitch import _ask, _json, _field

SKILL = Path(__file__).parent / "custom_skills" / "h3-product-commercial" / "scene-brief" / "SKILL.md"
ROLE = r"女士|女性|女子|女人|女生|女孩|男人|男子|男士|男性|男生|模特|人物|使用者|代言人|主角|女主|男主|情侣|夫妻|妈妈|爸爸|运动员|演员|她|(?<!其)他"
VERB = r"使用|用完|用后|用了|用过|涂抹|抹上|佩戴|穿上|戴上|穿着|试用|拿起|手持|喷上|喝|走|跑|闻|体验|出镜|展示|打开|演示|坐在|步入|踏入|经过|转身|回眸"
CAST = re.compile(fr"(?:{ROLE})[^，,。；\n]{{0,10}}(?:{VERB})|(?:让|拍一?个?|跟拍|出现|一位|一个|要有)(?:一位|一个)?(?:{ROLE})|(?:{ROLE})(?:在|从|把|将)|(?:用完|使用后|使用之后|穿上|戴上).{{0,9}}(?:{ROLE})|\b(?:woman|man|model)\s+(?:is |who )?(?:using|wearing|holding|walking|uses|wears)\b",re.I)
NO_CAST = re.compile(r"不要(?:出现|有|加|拍|用|任何)*(?:人物|人像|人出镜|模特|演员|人(?!物|声|像))|不(?:出现|含|用|拍|加|需要)(?:任何)?(?:人物|人像|模特|演员|人出镜)|只拍(?:这件|这款)?(?:商品|产品|静物)|无人物|无人出镜|不出镜|纯静物|纯产品展示|不让.{0,5}出镜|no (?:people|person|model)\b|product[ -]only",re.I)
HANDS = re.compile(r"只(?:露|拍|有|出现|看|见|展示)(?:一双|一只|双|她的|他的)?手|仅手部特写|hands.only",re.I)

HUMAN = re.compile(r"\b(?:woman|women|man|men|lady|male|female|model|couple|actor|actress|runner|athlete|girl|boy|person|performer|mother|father|she|he|her|his|their)\b|<Subject [2-9]>|女士|女子|男人|女性|男性|人物",re.I)
SENSORY = re.compile(r"\b(?:fabric|veil|silk|dress|flutter|petal|flower|blossom|hair|breeze|curtain|wind|tendril|trail|waft|wisp|ribbon|wave|billow|flow|swirl|mist|ripple|drift|air|vortex|particle|scent|fragrance|aroma|sway|gown|scarf)\w*\b",re.I)

def solo_only(s):
    s=re.sub(r"(?:不要|不用|不需要)(?:人物|模特|演员|人)(?:开口|说话|讲话|口播|对白|对嘴|解说|念白|配音|出声)", "",s)
    return bool(NO_CAST.search(s) and not HANDS.search(s))

def scene_plan(llm,brief,content,params,complete,reply,solo,guide,seconds):
    from .ad_voice import instructions, EMPTY_BRIEF
    s=instructions(brief).strip()
    if not s or s==EMPTY_BRIEF:return {}
    hands=bool(HANDS.search(s))
    required="OBJECT" if solo else "HANDS" if hands else "CAST" if CAST.search(s) else ""
    # Don't use a voice-over actor or a target audience as evidence of an on-screen role.
    if not required and re.fullmatch(r"(?:请|加|一段|一句|来|给我|需要|做|要|配|个|普通话|女声|男声|画外音|旁白|配音|口播|解说|[。！ ，、])+",s):
        return {}
    guard="按简报判断人物是否入画。" if not required else "已确认画面角色模式为 "+required+"，必须遵守，不要切回纯棚拍。"
    if guide:guard+="机位和切点由白模控制，只安排角色表演与场景。"
    if re.search("澎湃|震撼|爆发|恢宏|磅礴|冲击力|气势|动感",s):
        guard+="优先体现强烈的空间、动势和速度变化。变化要占满广角画面，不能只有微风和轻柔光斑。"
    request={"type":"text","text":guard+"\n用户原始需求："+brief}
    # Keep the primary and supporting stills; motion has a separate timing pass.
    refs=[]
    for x in content:
        if x.get("type")=="text" and ("<Video " in x.get("text","") and "source," in x.get("text","")):break
        if x.get("type")=="image_url":refs.append(x)
    raw=_ask(llm,SKILL.read_text("utf8"),[request,*refs[:6]],params,complete,reply,.32,440)
    obj=_json(raw)
    if not isinstance(obj,dict):obj={}
    cast=required or _field(obj,"cast",12).upper()
    if cast not in ("CAST","OBJECT","HANDS"):cast="AUTO"
    data={k:_field(obj,k,110) for k in ("place","action","change","camera")}
    if guide or re.search("固定机位|固定镜头|镜头不动|锁死机位|一镜到底|静止镜头|不运镜",s):
        data["camera"]=""
    data.update(cast=cast, woman=bool(re.search("女士|女性|女子|女生|女主|女人|她",s)),
                scent=bool(re.search("香气|生香|芬芳|香味|留香|闻香|香风|香氛|芳香|香飘|香韵",s)),
                dynamic=bool(re.search("澎湃|震撼|爆发|恢宏|磅礴|冲击力|气势|动感",s)),
                single=bool(guide or seconds<8 or re.search("一镜到底|不切镜|长镜头|单镜头|连续镜头",s)))
    data["packshot"]=not data["single"] and not re.search("结尾|最后|收尾|结局|结镜|定格|以.{0,15}结束|不切|固定|静止|分镜|脚本|秒|不露产品|不出现产品",s)
    return data

def direction(scene):
    if not scene:return ""
    if scene.get("montage"):
        from .ad_montage import direct
        return direct(scene)
    cast=scene["cast"]
    role={"CAST":"人物叙事。用户要求的角色必须在画面内表演，即使仅上传商品图也要安排演员。无台词不等于无人。","OBJECT":"实物或场景叙事。严格遵守用户对人物的限制。","HANDS":"手部演示。按简报限制，只让手部与实物入镜。","AUTO":"根据可见主体和原始要求决定出镜角色。"}[cast]
    parts=[role]+[label+scene[key] for label,key in (("实景：","place"),("动作：","action"),("变化：","change"),("摄影：","camera")) if scene.get(key)]
    if scene.get("refs"):
        from .ad_refs import directions
        parts.append(directions(scene))
    if cast=="CAST":
        parts.append("第一镜就要看到人物和商品的关系。人物不是画外听众，使用动作和使用后的变化至少占全片一半。英文分镜各段明确写出人物、动作和摄影机位移。人物无参考时只用文字设定一位着装完整的虚构成年演员，不能将演员绑定到商品图或不存在的图号。不得只拍瓶身、盖子与反射。白模、指定景别和禁露脸要求优先。")
        if scene.get("packshot"):parts.append("除非已有指定结尾，最后一拍硬切到同一环境中主商品占画面近一半的清晰近景，背景保留刚才的变化，与广角形成反差。单独写这一镜及时间，不用远景角落小道具代替主商品。")
        if scene["scent"]:parts.append("香气是意象。明确写出一个具有气味联想的可见载体，先在使用处出现，再绕人物全身到远处，近景和远景用同一载体呼应。避免仅头发飘动或无形空气。")
        if scene["dynamic"] and scene.get("camera"):parts.append("澎湃感要通过跟随人物的大幅运镜、运动速度反差和宽景空间展开体现。英文分镜清楚写出一次摄影机加速的时间、方向、终点和宽景揭示，不能全程只写 slow / gentle。")
    return "\n".join(parts)

def visual_issues(text,scene):
    if not scene:return []
    shots=re.split(r"(?im)^\s*detailed_description\s*[:：]",text,maxsplit=1)[-1]
    shots=re.split(r"(?im)^\s*(?:overall_soundscape|non_diegetic_music|voiceover_cn)\s*[:：]",shots,maxsplit=1)[0]
    shots=re.sub(r"<d>.*?</d>|\b(?:no|without) (?:visible )?(?:woman|man|person|people|model|actors?)\b","",shots,flags=re.S|re.I)
    if scene.get("refs"):
        from .ad_refs import check
        faults=check(text,shots,scene)
        if faults:return faults
    if scene.get("no_indicators"):
        from .ad_montage import factual_issues
        warnings=factual_issues(shots)
        if warnings:return warnings
    if scene.get("montage"):
        from .ad_montage import issues
        return issues(shots,scene)
    if scene.get("cast")!="CAST":return []
    problems=[]
    if not HUMAN.search(shots) or (scene["woman"] and not re.search(r"\b(?:woman|female|lady|she|her|women|girl|actress)\b|女士|女子|女性",shots,re.I)):
        problems.append("The user requested a visible performer. Show the specified actor using the product and show the aftermath in detailed_description. Only the product comes from Picture 1.")
    if not re.search(r"\b(?:appl\w*|us(?:e|ed|es|ing)|dab\w*|tap\w*|touch\w*|wip\w*|press\w*|rub\w*|smooth\w*|dispens\w*|massag\w*|sip\w*|wear\w*|spray\w*|mist\w*|drink\w*|hold\w*|lift\w*|put\w*|plac\w*|set\w*|walk\w*|step\w*|turn\w*|rais\w*|reach\w*|breathe\w*|inhal\w*|strid\w*|grip\w*|fingers?|fingertips?|hand\w*)\b",shots,re.I) and scene["scent"]:
        problems.append("Show the product interaction or the immediately visible result of use on the character, not a package-only shot.")
    if scene["scent"] and not SENSORY.search(shots):
        problems.append("Make the sensory effect visible through an environmental movement around the performer in the actual shots.")
    if scene["dynamic"] and scene.get("camera") and not re.search(r"(?:camera|lens|tracking|dolly|crane|orbit|arc shot|steadicam|gimbal)[^.\n]{0,90}(?:track|move|pull|follow|arc|sweep|orbit|glide|swing|pan|doll|crane|rise|circl|zoom|tilt|surg)|(?:tracking|orbiting|crane|dolly|arc|whip pan|sweeping|moving|travelling|swooping|pull.back) (?:shot|camera|move)",shots,re.I):
        problems.append("The energy request needs a real moving camera, following the actor through a space. State the camera movement explicitly, such as Camera tracks, or Camera arcs.")
    if scene["dynamic"] and scene.get("camera") and not re.search(r"fast|quick|rapid|accelerat|swift|speed|rush|sudden|whip|surg|burst|dramatic|sweep|forceful|brisk|powerful|expansive|grand|soar|vast|swoop|flew|fly|flies|加速|快速|急速|猛|大幅",shots,re.I):
        problems.append("Stage a distinct surge in scale or speed in the wide reveal. State how the camera accelerates and what it reveals.")
    return problems
