"""Single-product brand photography and shot-list review for the local H3 node."""
from pathlib import Path
import re
from .ad_pitch import _ask, _json, _field

SKILL=Path(__file__).parent/"custom_skills"/"h3-product-commercial"/"product-montage"/"SKILL.md"
CUSTOM=re.compile(r"一镜|长镜头|[单连]镜头|连续拍|不切|无切|固定|只拍|静止|机位|不动|运镜|镜头|分镜|照搬|复刻|视频|开场|结尾|定格|首帧|尾帧|脚本|\d+\s*秒|白[模膜]|one.take|single shot|static|locked|no cuts",re.I)
PREMIUM=re.compile(r"高端|高级|奢华|精品|大片|品牌|形象片|宣传片|质感|轻奢|旗舰|premium|luxury",re.I)
SALES=re.compile(r"带货|种草|叫卖|优惠|促销|折扣|直播|下单|限时|推荐|导购|口播|安利|价格|领券|购买链接")

def plan_montage(llm,brief,content,params,complete,reply,duration):
    img=next((x for x in content if x.get("type")=="image_url"),None)
    if not img:return {}
    user=[{"type":"text","text":"用户说明："+(brief or "留空，请独立看图创意。")},img]
    fields=("idea","world","hook","context","peak","hero")
    for temp in (.52,.25):
        data=_json(_ask(llm,SKILL.read_text('utf8'),user,params,complete,reply,temp,540))
        row={k:_field(data,k,100) for k in fields} if isinstance(data,dict) else {}
        if row and all(row.values()):break
        user[0]["text"]+=" 六个必填键分别为 idea, world, hook, context, peak, hero。每个键值是短字符串。"
    if not row or not all(row.values()):
        raise ValueError("商品摄影策划缺少有效镜头内容，请重新运行提示词节点。")
    keys=['hook','context','peak','hero'] if duration>=12 else ['hook','peak','hero']
    times=[0,.18,.43,.74,1] if len(keys)==4 else [0,.30,.68,1]
    board=[f"Shot {i+1} ({duration*times[i]:g}-{duration*times[i+1]:g}s) {row[k]}" for i,k in enumerate(keys)]
    return dict(cast="OBJECT",montage=board,place=row["world"],change=row["idea"],action=row["peak"],camera=" → ".join(board))

def direct(scene):
    board=scene["montage"]
    return ("独立多机位商品广告。主题："+scene['change']+"。布景："+scene['place']+
            "。依次逐镜拍摄，英文 detailed_description 分行写齐以下 "+str(len(board))+" 镜。保留各镜时间。每次换镜在新镜头时间后写 Hard cut to，紧接明显不同的景别和新机位。明确写出摄影机运动方向，不允许以 continues 或 remains 续接前一段。至少一次 macro、一次从高处重建空间或侧面低机位，两个不同方向的摄影动作，最后完整商品稳定收束。各镜环境、商品结构和物理状态连续，无人无手。只呈现正常工作状态，禁止演示虚构机构。最后用形状、颜色或运动回扣开场。\n"+"\n".join(board))

def issues(shots,scene):
    if not scene.get("montage"):return []
    expected=len(scene["montage"])
    errors=[]
    shots=re.sub(r"<Subject \d+>","the product",shots,flags=re.I)
    if len(set(re.findall(r'\bShot\s*#?\s*(\d+)\b',shots,re.I)))<expected or len(re.findall(r'\bhard\s+cut\b',shots,re.I))<expected-1:
        errors.append(f"Write {expected} numbered Shot paragraphs. Begin every new shot after Shot 1 with Hard cut to. Do not continue the previous camera move.")
    if not re.search(r"macro|extreme.close|ultra.close|detail shot|tight close",shots,re.I) or not re.search(r"wide|long shot|medium.long shot|hero frame|showing all|full (?:view|product|shot)|entire|whole product|hero shot|full.frame",shots,re.I):
        errors.append("Include an extreme macro shot AND an independent wide hero shot showing the entire product.")
    motions=(r"side.track|pushes sideways|slide|slid[ei]|glid|track|truck|lateral|sideways|pan(?:s|ning)?\b|doll(?:y|ies) (?:left|right)",r"orbit|arcs?\b|arc[hs]ing|circl|curv|rotat",r"push|pull|zoom|doll|mov\w* (?:in|back|closer)|approach",r"cran|tilt|descend|ris(?:es|ing)|sweep|lift|drop[s ]|boom")
    if sum(bool(re.search(m,shots,re.I)) for m in motions)<2:
        errors.append("Give separate shots two different camera paths. Use a lateral camera slide and a short camera arc or push-in. A slow vertical pan alone is insufficient.")
    return errors

def cut_labels(text,scene):
    """Add explicit edit markers to already numbered, independent shots only."""
    if not scene.get("montage"):return text
    markers=list(re.finditer(r"(?im)^[ \t]*Shot\s*#?\s*(\d+)\s*(?:\([^\n)]*\)|\[[^\n\]]*\])?\s*[:：-]\s*",text))
    if [int(x[1]) for x in markers]!=list(range(1,len(scene["montage"])+1)):return text
    for i in range(len(markers)-1,0,-1):
        at=markers[i].end()
        if re.search(r"(?i)hard cut\b",text[markers[i-1].end():at].rstrip()[-20:]):continue
        if not re.match(r"(?i)(?:hard\s+)?cut\b",text[at:]):
            text=text[:at]+"Hard cut to "+text[at:]
        elif re.match(r"(?i)cut\b",text[at:]):
            text=text[:at]+"Hard "+text[at:]
    return text

def rebuild(llm,text,scene,params,complete,reply):
    """Use the accepted product-specific visual plan for structurally invalid descriptions."""
    board=scene.get("montage")
    if not board:return text
    bounds=re.search(r"(?ims)^([ \t]*detailed_description[ \t]*[:：]).*?(?=^[ \t]*(?:overall_soundscape|non_diegetic_music|voiceover_cn|retention_analysis)[ \t]*[:：])",text)
    if not bounds:return text
    user="Environment: "+scene["place"]+"\n"+"\n".join(board)
    sys="Translate the supplied shot list into English in the same order. Return a JSON object with keys s1, s2, s3 and s4 if present. Each value is a short English description of only the product, action and set. Retain the specific physical change in each shot. One product from <Picture 1>, no hands, no people, no text. No timing, no headings, no audio, do not add camera commands."
    obj=_json(_ask(llm,sys,user,params,complete,reply,.15,440))
    if not isinstance(obj,dict):return text
    descriptions=[_field(obj,"s"+str(i+1),350) for i in range(len(board))]
    if not all(descriptions):return text
    # Match the distances and directions specified by product-montage.
    angles=["Extreme macro shot on a recognizable product detail.","High-angle view, camera slides sideways across the foreground.","Low angle, camera arcs briefly around the subject.","Wide hero shot of the entire product, slow push in, then hold steady."]
    if len(board)==3:angles.pop(1)
    out=[]
    for i,(label,lens,action) in enumerate(zip(board,angles,descriptions)):
        out.append(label.split(")")[0]+"): "+("Hard cut to " if i else "")+lens+" "+action)
    return text[:bounds.start()]+bounds[1]+"\n"+"\n".join(out)+"\n\n"+text[bounds.end():]

def factual_issues(shots):
    affirmative=re.sub(r"(?i)\b(?:without|no|never|avoid)\b[^.;\n]{1,90}","",shots)
    if re.search(r"\b(?:indicator|status light|LED|power light|warning light|digital display|shut.?off light|light on the base|light turns (?:red|green))\b",affirmative,re.I):
        return ["Remove the invented indicator, switch, display or light completely. Show only normal use. Do not stage a supposed shutdown mechanism."]
    return []
