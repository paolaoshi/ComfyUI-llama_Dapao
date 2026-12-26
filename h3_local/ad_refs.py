"""Plan a commercial around the actual still references, not the upload slots."""
import re
from pathlib import Path
from .ad_pitch import _ask, _field, _json

SKILL=Path(__file__).parent/"custom_skills"/"h3-product-commercial"/"reference-direction"/"SKILL.md"
ROLES={"ACTOR":"演员","PLACE":"场地","DETAIL":"同款细节","STYLE":"仅风格","IGNORE":"不使用"}
CUSTOM=re.compile(r"分镜|一镜|一镜到底|不切|连续镜头|单镜头|固定镜头|镜头不动|长镜头|不要切换|镜到底|固定机位|运镜照|只要一个镜头|不运镜|秒|shot list|one.take|single shot|no cut|locked.off",re.I)

def plan(llm,brief,content,params,complete,reply,duration,solo):
    from .ad_scene import HANDS,CAST
    from .ad_voice import EMPTY_BRIEF,instructions
    raw="" if brief.strip()==EMPTY_BRIEF else brief.strip()
    s=instructions(raw)
    pics=[x for x in content if x.get("type")=="image_url"]
    if not 2<=len(pics)<=9:return {}
    one=bool(re.search("一镜|不切|单镜头|连续镜头|长镜头|固定机位|single shot|one.take",s,re.I))
    count=0 if CUSTOM.search(s) or duration<8 else 4 if duration>=12 else 3
    measure="一镜到底，绝不切换" if one else f"{count}个不同机位" if count else "依照简报和时长自行决定"
    night=bool(re.search(r"夜里|夜间|深夜|夜晚|夜景|晚上|入夜|夜幕|夜色|黑夜|night(?:time)?\b|after dark",s,re.I) and not re.search("不要.{0,3}夜|不在夜|不是夜|从白天|日夜|到天亮|变成白天|夜转|从夜|白天到",s))
    q=[{"type":"text","text":f"时长{duration}秒，{measure}。用户原话："+(raw or "留空，依据附图的用途自主策划。")}]
    if night:
        q[0]["text"]+=" 用户明确指定夜间。参考场地仅保留布局、地标、物件，不继承图中日光。每一镜都在入夜后，环境深暗，窗外黑蓝，白天光斑由局部实景灯光代替。"
    for i,x in enumerate(pics,1):q.extend([{"type":"text","text":f"图{i}"},x])
    ids=list(range(2,len(pics)+1))
    for temp in (.32,.16):
        row=_json(_ask(llm,SKILL.read_text("utf8"),q,params,complete,reply,temp,700))
        if not isinstance(row,dict):row={}
        roles={i:_field(row,"p"+str(i),12).upper() for i in ids}
        if all(x in ROLES for x in roles.values()) and _field(row,"camera",450):
            if not count or len(re.split("[|｜]",row["camera"]))>=count or temp==.16:break
            q[0]["text"]+=f" camera 必须含{count}段不同机位，用 | 分隔。"
            continue
        q[0]['text']+=" 缺少字段，请给出合法的角色枚举，必填："+",".join("p"+str(i) for i in ids)+",cast,place,action,change,camera。"
    if not row or not all(x in ROLES for x in roles.values()) or not _field(row,"camera",450):return {}
    if solo:roles={i:("IGNORE" if x=="ACTOR" else x) for i,x in roles.items()}
    if solo:cast="OBJECT"
    elif HANDS.search(s):cast="HANDS"
    elif "ACTOR" in roles.values() or CAST.search(s):cast="CAST"
    else:cast=_field(row,"cast",8).upper() if s else "OBJECT"
    if cast not in ("CAST","HANDS","OBJECT"):cast="OBJECT"
    names="、".join("图"+str(i)+ROLES[v] for i,v in roles.items())
    data={k:_field(row,k,450 if k=="camera" else 120) for k in ("place","action","change","camera")}
    data.update(night=night,cast=cast,refs=roles,labels=names,edit_count=count,continuous=one,
                woman=bool(re.search("女士|女主|女性|女人|她",s)),scent=bool(re.search("生香|香氛|闻香|香气|芬芳|留香",s)),
                dynamic=bool(count and re.search("澎湃|震撼|爆发|恢宏|磅礴|冲击力|气势|动感",s)),single=one,packshot=False)
    style_cast(llm,s,pics,data,params,complete,reply)
    return data

def directions(scene):
    text=["附图分工："+scene["labels"]+"。严格绑定上传顺序，在主体或保留说明中写出商品 <Subject 1> 来自 <Picture 1>。不要将道具认成商品。"]
    for i,r in scene["refs"].items():
        if r=="IGNORE":
            text.append(f"完全排除图{i}和里面的人物，不在英文正文引用。")
        else:
            text.append(f"在英文正文明确写 <Picture {i}> 的{ROLES[r]}用途并在画面实现，编号不可错换。")
    text.append(dress_rule(scene))
    if scene["cast"]=="OBJECT":
        text.append("只有物和环境。商品按图1开合状态与支撑关系静置，禁止包盖、按钮、灯具或拉链自动开关、弹起、喷洒、变形，不能出现人、手或人物倒影。通过真实环境运动、视差和光线表现变化。")
    if scene.get("night"):
        text.append("用户要求夜景，必须在英文每一镜中写明 after dark 或 at night 和具体夜间光源。附图只绑定场地结构，retention_analysis 说明完全重新布光。窗外深藏蓝、玻璃只映室内灯光，窗帘遮住外景。避免对着窗外亮处构图。所有镜头都保留商品局部暖光、低照度暗背景和深色阴影，禁止日照、高亮外景。首镜商品已经在画内。")
    if scene["continuous"]:
        text.append("全片一镜到底，单个连续视角，禁止切镜。")
    elif scene["edit_count"]:
        text.append(f'按已选拍法用 {scene["edit_count"]} 个镜头，每镜另起一行 Shot N (起止秒数):。首镜必须在画面里明确写出 <Subject 1> 与附图的空间关系，绝不先空拍环境。后续各镜用 Hard cut to 切到新的轴线、距离和焦点，至少两种机位运动。结尾让观众看清完整商品。')
    return "\n".join(text)

def check(text,shots,scene):
    faults=dress_checks(text,scene)
    for i,r in scene["refs"].items():
        if r!="IGNORE" and not re.search(r"<Picture\s+"+str(i)+r">",text,re.I):
            faults.append(f"Include the exact uploaded token <Picture {i}> as {r} in subject_definitions or retention_analysis and use its visual traits in the shots.")
    if scene.get("night"):
        if not re.search(r"\b(?:night\w*|after dark|midnight)\b",shots,re.I) or re.search(r"\b(?:sunlight|sunny|daytime|afternoon|morning light)\b",shots,re.I):
            faults.append("Every shot takes place after dark. State night explicitly in the shots, including the lighting on the product and a dark navy exterior.")
    if scene["continuous"] and re.search(r"\b(?:hard cut|cut to|shot 2)\b",shots,re.I):
        faults.append("Use one continuous take only.")
    if scene["edit_count"] and len(re.findall(r"\bhard cut\b",shots,re.I))<scene["edit_count"]-1:
        faults.append("Use the requested number of distinct shots. Mark every edit after the first shot with Hard cut to, and change angle.")
    if scene["cast"]=="OBJECT":
        positive=re.sub(r"(?i)\b(?:no|never|without|avoid)\b[^.;\n]{0,80}","",shots)
        if re.search(r"\b(?:woman|man|girl|boy|hands?|fingers?|person|model wearing|she|he)\b",positive,re.I):
            faults.append("Remove visible people and body parts. The product and its setting carry the story.")
        if re.search(r"\b(?:flap|bag|clasp|cover|zipper|lid|buckle)\b[^.;\n]{0,55}\b(?:snaps?|swings?|lifts?|opens?|closes?|opening|closing|unfastens?|clicks? shut)\b",positive,re.I):
            faults.append("No autonomous opening or closing. Keep the product in the exact physical configuration of Picture 1. Move the viewpoint, never the clasp, lid or flap.")
    return faults


def clean_cuts(text,scene):
    """Avoid duplicating the same transition before and after a numbered marker."""
    if not scene.get("refs"):return text
    return re.sub(r"(?im)^[ \t]*hard\s+cut\s+to[ \t]*[.:]?[ \t]*\n[ \t]*(Shot\s*#?\s*\d+[^\n]{0,55}?:[ \t]*)(?=hard\s+cut\b)",r"\1",text)


def voice_notes(line,scene,brief):
    """Do not fill silent action beats with a running description of the pictures."""
    if not scene.get("refs") or re.search(r"逐字|原样|照读|解说动作|描述画面|逐镜讲解",brief):return []
    planned=brief+" "+scene.get("action","")+" "+scene.get("camera","")
    notes=[]
    setting=planned+" "+scene.get("place","")
    for place in re.findall(r"地铁|站台|公交站|车站|机场|高铁|写字楼|办公室|咖啡馆|客厅|卧室|厨房|图书馆|天台|电梯|海边|海岸|沙滩|校园|健身房|商场|酒店|街角|会场",line):
        if place not in setting:
            notes.append("不要自行命名地点，不引入具体建筑或交通工具。")
            break
    for event in (r"(?:推|拉|打|关)开?[^，。]{0,3}门|开门|门开合",r"按下[^，。]{0,3}(?:开关|按钮|按键)",r"拉开[^，。]{0,3}拉链",r"走出[^，。]{0,3}电梯"):
        if re.search(event,line) and not re.search(event,planned):
            notes.append("删掉画面里没安排的动作。")
            break
    verbs=r"推开|拉开|打开|关上|握住|单手|双手|拎起|拿起|提起|转身|放下|迈步|迈出|走进|走出|抬起|按下|戴上|轻轻抚|扣上|松开"
    if len(re.findall(verbs,line))>=2 or re.search(r"握住提手|手提手|提起提手|单手提包|手握包柄",line):
        notes.append("动作交给画面。不要把镜头或手势念出来。用一句会让目标用户想到自己的话，抓住具体使用时刻和情感，不能编造效果。")
    return notes

import json

_KEEP_DRESS=re.compile(r"(?:保留|保持|沿用|照着?|按|还穿|就穿|不换|不要换|别换|不能换|别改|不要改|不改|不能改|不许换|原图|原样).{0,10}(?:服装|衣服|着装|穿搭|衣着|原装|造型|这身|那身|穿着|装束|围裙|制服)|(?:衣服|服装|着装|穿搭|衣着|这身|造型|装束|围裙|制服).{0,9}(?:保留|不变|照旧|原样|一致|别换|沿用|照原|不改|保持|不要换|不能换)|原衣|原服装|原穿搭|不要换装|不换装|keep.{0,16}(?:outfit|clothes|uniform)|same outfit",re.I)
def keep_dress(brief):
    s=re.sub(r"(?:(?:无须|无需|不用|不必|不需要|不要|别)(?:再|特意)?(?:保留|保持|沿用|照搬|照着|照|按)|不要穿|别穿|换掉|脱掉|去掉|不同于)(?:图[二三四五六七八九\d]|原图|原来|人物|参考图|照片|里的?|的|中|这套|原)*(?:衣服|服装|原装|衣着|穿搭|造型|装束|围裙|制服|着装)", "", brief)
    if re.search(r"(?:衣服|服装|穿搭|着装|衣着|装束|造型|原装|这身|原图|原来的).{0,5}(?:换成|换掉|改成|换为|重搭|重新搭配|重新设计|另选|另配)|(?:把|将|请|给|让).{0,6}(?:换成|改穿|换上)|(?:别|不要)(?:再|穿)?(?:原图|原来|照片)(?:中|里|上|的)*(?:服装|衣服|穿搭|围裙)",s) and not re.search("别换|不要换|不许换|不能换",s):return False
    return bool(_KEEP_DRESS.search(s))

def style_cast(llm,brief,pics,scene,params,complete,reply):
    actors=[i for i,r in scene["refs"].items() if r=="ACTOR"]
    if not actors or scene["cast"]!="CAST":return
    if keep_dress(brief):
        scene["wardrobe_keep"]=True
        return
    role=("你是商业摄影造型师。主图是唯一商品。人物照片只绑定身份、脸型、发型、年龄，不规定职业、穿着和道具。"
          "按用户指定的新造型优先，否则结合商品颜色、天气、场所、动作和受众，重新设计一套明显有别于照片的完整穿搭。"
          "判断是否确需职业装，不照搬原图工作服、制服、围裙或抢眼配饰。面料版型要适合人物活动，服装与商品要有明度或颜色反差，商品清晰无遮挡，不重复商品。"
          "主商品为衣裤鞋帽时该件必须用图1，其他单品配合它。保持同一人物各镜穿着一致。"
          "每个演员返回独立键 p加原图数字。值为一句精炼英文服装名词短语，包含颜色、面料、上装和下装，限18个词。不要提旧衣服、否定句、人物外貌、品牌、地点、动作、包或耳机。"
          "再给一个 note 字段写中文造型概括，限22字。只输出合法JSON。")
    q=[{"type":"text","text":"用户要求："+(brief or "自动搭配")+"。实景："+scene["place"]+"。动作："+scene["action"]+"。演员图号："+str(actors)}]
    for i in [1]+actors:
        q.extend([{"type":"text","text":f"图{i}"},pics[i-1]])
    for t in (.36,.16):
        row=_json(_ask(llm,role,q,params,complete,reply,t,150+80*len(actors)))
        if not isinstance(row,dict): continue
        outfits={i:_field(row,"p"+str(i),168).strip(". ") for i in actors}
        if all(re.fullmatch(r"[A-Za-z][A-Za-z ,.'’&-]{7,167}",s) and not re.search(r"\b(?:without|not|instead|no|original|same)\b",s,re.I) for s in outfits.values()):
            scene["outfits"]=outfits
            scene["styling"]=_field(row,"note",48)
            return
        q[0]["text"]+=" 造型字段请用简短英文名词短语，仅字母、连字符和逗号。"

def dress_rule(scene):
    if scene.get("wardrobe_keep"):
        return "按用户要求保留人物图原有衣服及颜色，英文主体定义明确写原穿搭，整片一致。"
    if scene.get("outfits"):
        return ("人物照只约束脸、发型、年龄，不复刻服装、职业和道具。服装商品以图1为准。请把以下新服装原词写进 subject_definitions 和人物第一次出现的镜头，在 retention_analysis 只保留身份和新造型。绝不描述旧衣物，哪怕是否定句。全程同装。"+
                " ".join(f"<Picture {i}>: {s}." for i,s in scene["outfits"].items()))
    if scene.get("cast")=="CAST" and "ACTOR" in scene.get("refs",{}).values():
        return "按简报为演员选择与商品和场地相衬的穿搭。人物图只绑定脸与发型。"
    return ""

def dress_checks(text,scene):
    notes=[]
    for i,outfit in scene.get("outfits",{}).items():
        words=set(re.findall(r"[a-z]{4,}",outfit.lower()))-{"with","wearing","short","sleeve","long","over","light","dark","pair"}
        if words and len(words.intersection(re.findall(r"[a-z]{4,}",text.lower())))<min(2,len(words)):
            notes.append(f"State the new wardrobe for the actor from <Picture {i}> in the subject definition and the first shot: {outfit}.")
    if scene.get("outfits"):
        for item in ("apron","uniform","chef's hat","lab coat"):
            if item in text.lower() and item not in str(scene["outfits"]).lower():
                notes.append("Remove all references to the source workwear, even in negative descriptions. Keep only the new outfit.")
    return notes


def supplementary_dress(llm,brief,content,n,scene,params,complete,reply):
    """Style actors in dialogue/video-led projects without changing their shot plan."""
    if n<2 or scene.get("refs") or scene.get("cast") in ("OBJECT","HANDS") or re.search(r"提示词.{0,3}(?:不改|不能改|照抄|不许改|保持原样)|原样输出|逐字输出|不许改写",brief):return {}
    pics=[v for v in content if v.get("type")=="image_url"][:n]
    if len(pics)!=n:return {}
    prompt=("只判断参考照用途，不改分镜。图1是商品。只把其余图中明确要出镜的人物参考记作演员，不把背景路人、商品细节、服饰样品和风格参考当演员。"
            "只输出JSON，actors是演员图编号数组，没有则空数组。place是当前场景中文短语。")
    q=[{"type":"text","text":"用户简报："+brief+"。场景："+scene.get("place","")}]
    for i,pic in enumerate(pics,1):q.extend([{"type":"text","text":f"图{i}"},pic])
    r=_json(_ask(llm,prompt,q,params,complete,reply,.15,150))
    if not isinstance(r,dict) or not isinstance(r.get("actors"),list):return {}
    actors={i:"ACTOR" for i in range(2,n+1) if any(str(t)==str(i) for t in r["actors"])}
    if not actors:return {}
    profile=dict(cast="CAST",refs=actors,place=scene.get("place") or _field(r,"place",80),action=scene.get("action",""))
    style_cast(llm,brief,pics,profile,params,complete,reply)
    return profile
