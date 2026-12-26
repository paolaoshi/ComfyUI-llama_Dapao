"""Story/copy pass and final soundtrack selection, using the existing local LLM."""
import json
import re
from pathlib import Path
from .ad_pitch import ROOT, _ask, _json, _issues

CATALOG = {
 "MOON": [
  "月光 · 德彪西《月光》",
  "柔光、亲密、停顿",
  "竖琴与弦乐"
 ],
 "FLOW": [
  "微风 · 德彪西《第一号阿拉伯风格曲》",
  "出发、自在、轻盈",
  "长笛与竖琴"
 ],
 "DREAM": [
  "珍藏 · 舒曼《梦幻曲》",
  "珍惜、纪念、两人默契",
  "小提琴与竖琴"
 ],
 "FRENCH": [
  "回望 · 柴可夫斯基《古老的法兰西歌曲》",
  "独处、回忆、安静",
  "单簧管与竖琴"
 ],
 "WALTZ": [
  "自信 · 勃拉姆斯《圆舞曲》Op.39 №10",
  "时髦、步伐、主见",
  "弦乐与拨弦"
 ],
 "RAG": [
  "俏皮 · 乔普林《演艺人》",
  "玩笑、朋友、意外",
  "马林巴与拨弦"
 ],
 "MARCH": [
  "有序 · 柴可夫斯基《木偶兵进行曲》",
  "收纳、排列、效率",
  "拨弦与马林巴"
 ],
 "RUSH": [
  "锋芒 · 布格缪勒《阿拉伯风格曲》",
  "速度、力量、反差",
  "竖琴与大提琴"
 ]
}

def emotional_take(llm,brief,card,plan,seconds,solo,params,complete,reply,unsupported,conflict,slogan,guide):
    if seconds<8 or re.search("折扣|半价|买一送|满减|双十一|优惠|促销|只介绍|参数|说明书|教程|功能演示",brief):return ""
    label=card.get("product","")
    if (card.get("angle") not in ("风格搭配","送礼心意") and
        not re.search("水杯|随行杯|马克杯|杯子|香水|香氛|香薰|首饰|手表|珠宝|项链|耳饰|口红|纪念|礼物|情绪|给自己|犒劳|松弛|心意|送她|送他|约会|想念|宠爱|取悦|仪式感",brief+label)):return ""
    clean=brief.replace(slogan,"").strip() if slogan else brief
    if "自主策划有声商品短片" in clean:clean=""
    talk=plan["mode"]=="TALK"
    hi=max(9,round(seconds*(1.55 if talk else 2.55))-len(slogan.rstrip("。！!")))
    purpose="送礼" if re.search("礼物|送她|送他|送礼|送给|送爱人|送女|送男|给女友",clean) else "个人偏爱"
    if re.search("送自己|给自己|自己买|不等谁送",clean):purpose="自己选择"
    if "水杯" in clean:label="水杯"
    if "香水" in label:label="香水"
    if "杯" in label and "保温" not in brief:label="水杯"
    context={"用户简报":clean,"商品":label,"购买动机":purpose,"事实仅供核对":card["evidence"],
             "谁说":"画面中的人物开口对朋友说，只有一句" if talk else "独立旁白，一到两短句",
             "限制":"只拍静物，无人无手" if solo else "表演克制，人物关系和场景服从上传的素材",
             "收尾另接勿重写":slogan,"字数上限":hi}
    if re.search("杯|水壶",label) and not re.search("喝一口|饮用|开盖|喝水|拧开",clean):
        context["道具"]="保持闭盖，靠移动、拿起、留在身边体现选择，不安排喝水或拧盖。"
    if purpose=="自己选择":context["限制"]+="。拒绝出现送礼者或礼物盒。"
    context.pop("事实仅供核对",None)
    context["限定"]="不提任何材质、装饰、颜色和功能。用最平常的物品叫法。用户口号单独加，不要写进line。"
    if purpose=="送礼":context["方向"]="以送礼人第一人称对收礼人说。让礼物和接下来两个人的一次约定发生关系。今天是这段记忆的起点，不能预设过去一起去过哪里。不要出现无依据的地点、其他商品或吃的。用当下的心意解释为何选这个礼物。"
    elif purpose=="自己选择":context["方向"]="自己对自己说，带一句想做却总为别人推迟的事。"
    elif re.search("御姐|气场|主见|通勤|商务",brief):context["方向"]="第一人称。一个忙碌的人有权决定自己何时停一停。想一件工作中具体的催促，再让她做一个自己的选择，借日用品给自己留出短短的一点时间。要能看懂前后变化，别列行程、别用抽象的宣言。"
    if purpose=="送礼" and "香水" in label:
        context["方向"]="这是写在礼物卡上又能当面说出的一句话。一个人想把今天的好心情留到以后，借嗅觉唤回这一天。说清楚谁希望和谁记住哪一天。可以问对方一个能以微笑回答的问题。杜绝未来留香的暗示。"
        context["实拍"]="只拍递出、接住礼物、听到这句话之后把礼物留在身边以及相视回应。不试喷，不把有盖的瓶子凑近鼻子。"
    if purpose=="自己选择":
        context["方向"]="用发自内心的第一人称心里话。有什么往常会等别人陪你才去做的事，今天自己就想去做？商品和那个当下的联系要听得出来。不要把仪式感、自我奖励、独立等创作意图直接念出来。"
    if "杯" in label:
        context["细节"]="要用完整日常名词杯子或水杯，不能只说这杯。让听者知道是什么让她想停一下，不以功能推销，也别只说带上它。"
    if "香水" in label:
        context["细节"]="必须说到香水、香味或香气。记忆从眼前这一次开始，不许冒出陌生地点、食物、旧事或生离死别。"
    user=json.dumps(context,ensure_ascii=False)
    def ask(role,question,temp,tokens):
        value=_json(_ask(llm,role,question,params,complete,reply,temp,tokens))
        return value if isinstance(value,dict) else {}
    def fix_format(t):
        if not isinstance(t,dict) or not t.get("line"):return t
        for k,backup in (("voice",plan["tone"]),("start",card["opening"]),("turn",card["proof"]),("end",card["finish"]),("wish",card["payoff"])):
            if not isinstance(t.get(k),str) or not t[k].strip():t[k]=backup
        return t
    choices=ask((ROOT/"emotion.md").read_text("utf8"),user,.74,510)
    choices={k:fix_format(v) for k,v in choices.items()}
    def check(t):
        if not isinstance(t,dict):return ["字段缺失"]
        if not all(isinstance(t.get(k),str) and t[k].strip() and not re.search(r"[\n<>{}]",t[k]) for k in ("line","wish","start","turn","end","voice")):return ["字段无效"]
        s=t["line"]
        errors=_issues(s,brief,solo,max(5,round(hi*.34)),hi,unsupported,conflict)
        if any(w not in brief for w in re.findall("下次约会她|出门前喷一点|送她一瓶|给她买|省得换杯|气场|高级感|犒劳|留个念想|仪式感|热咖啡|热茶|琥珀|持久|每一次|每一天|专属|值得拥有|不将就|悦己|她会|他会|她一定|时光|岁月|温柔以待|宠爱自己|满满|生活需要",s)):errors.append("去掉套话、假设与工艺介绍")
        if not re.search("必须出现|要说|原话|保留|口号|逐字|关键词|金句",clean):
            if re.search("仪式感|自我奖励|情绪价值|高级感|犒劳自己|悦己|专属时刻|宠爱自己|精致生活",s):
                errors.append("用一件小事让人感到它，不直接朗读抽象需求")
        if purpose=="自己选择" and not re.search("我|自己|一个人",s):errors.append("用第一人称，说出今天为自己做了什么决定")
        if any(w not in brief for w in re.findall("确认|确立|确信|存在感|价值感|愉悦感|满足感|幸福感|情绪|赋予|宣告|主权|私密感|不可侵犯|独自享受|掌控感|独立感|专属感|属于自己的|只为这一刻|为自己而活",s)):
            errors.append("删掉对心情的抽象总结。用日常口语给朋友说一件刚做的决定")
        if purpose=="自己选择" and not re.search("她|他|我|等|约|陪|一个人",s):
            errors.append("没有个人选择")
        if purpose=="送礼" and "香水" in label:
            if not re.search("今天|今晚|生日|这一天|这一晚|这一刻|记得|记住|想起|第一次",s):
                errors.append("指明值得记住的时刻，台词中自然说到今天、生日或这一天")
            if not re.search("我|你|咱",s) or re.search(r"(?:时|再|来|去)闻[。！!？?]?$|^(?:喷|闻|留点|试试)|每次闻|永远留|留到下次",s):
                errors.append("对恋人说一个完整的愿望，别说残句、命令或留香承诺")
        if purpose=="送礼" and re.search("她|他|给女朋友|送女友|送给爱人|一定会",s) and not re.search("第三人称|解说|给我推荐",clean):
            errors.append("从送礼人的口吻对收礼人说，不用第三人称")
        if any(s.count(w)>1 for w in ("出门","喷一下","下次约会","礼物","挑一")):
            errors.append("删去不必要的重复")
        if re.search("挑生日礼物|挑礼物|选支|选一瓶|早咖啡|午后茶|随手拿|下次出门前|出门前喷|她下次|下次约会她",s):
            errors.append("不要教人如何使用。换成一方对另一方说的话，有一句提议或心里话")
        if re.search("^(?:这款|这只|这瓶|这台|这是|给她买|送她|推荐)",s):errors.append("从顾客心里那件事说起")
        if slogan and slogan.rstrip("！!。") in s:errors.append("口号会单独接在后面")
        if any(w not in brief for w in re.findall("面馆|饭馆|餐馆|咖啡馆|那家|那条街|老地方|路过|记得回来|别的都|随它去|这味儿|闻着这味|有主权|掌控全场|说了算|随我|时间的主人",s)):
            errors.append("去掉未经交代的过往和地点，拒绝空泛宣言")
        if re.search("杯",label) and not re.search("水杯|杯子|杯盖|杯里的水|杯中|杯水|随行杯",s):errors.append("听众要能听出是在说杯子")
        if re.search("香水|香氛",label) and not re.search("香水|香味|香气|这缕香|这抹香|这瓶香|闻到|这阵香|气味|这个味道|这种味道",s):errors.append("台词中要有明确的香水、香气或闻到等词，把嗅觉和当天的事情连起来")
        if unsupported(" ".join(t[k] for k in ("turn","end")),brief):errors.append("删去无根据的演示")
        return errors
    editor=("你是挑剔的品牌创意编辑。只输出一个完整的六字段JSON，键为 line,wish,start,turn,end,voice，不写A/B。"
            "选有明确情感理由的一稿，允许重写。口语有一点反转，听完能想象一个值得为它花钱的具体瞬间。"
            "换成别的商品也通顺，或只介绍怎么用、什么场合买、外观漂亮、提醒爱自己，就必须重写。"
            "不编参数或他人反应，不念产品图英文。只讲一件事，让最后一个实拍动作回应前半句。送礼用两个人说得出口的约定，不许替对方预言。"
            "只给一句真正想说的话或一句问答。voice只写语气和停顿。不得超过用户字数上限，口号另加。")
    q=user+"\n"+json.dumps({k:{"提案":x,"修改":check(x)} for k,x in choices.items() if k in ("A","B")},ensure_ascii=False)
    def edit_line(draft,problems):
        # One rejected line must not throw away a usable story, especially for gifts.
        if not isinstance(draft,dict) or not draft.get("wish") or not draft.get("line"):return None
        clues={"商品":label,"买给谁":purpose,"用户":clean,"想让人记住":draft["wish"],"可见动作":draft.get("turn",""),
               "退稿原因":problems,"最多汉字":hi,"必须自然提到":("香水" if "香水" in label else "杯子" if "杯" in label else label)}
        rules=("作为一位真实的人，当面说一句话，最多两短句，具体、有弦外之音。"
               "送礼时请作为送礼人跟对方说，称呼你或我们，不说他她，不要指导别人送礼。"
               "自用则说此刻想为自己做什么。不能只是呼吁购买，不能介绍物品。"
               "一句话里需要有指定的名词。给听众留一个未来想起此刻的具体理由。"
               "不要写戏剧情节、走位、引号、代码或广告标题，只输出口语正文，收尾口号另外处理。")
        if purpose=="自己选择":
            clues.pop("想让人记住",None)
            clues.pop("可见动作",None)
            clues["情境"]="别总结自己的感受。短句，像说给熟悉的朋友听，第一句说一个原本在等的事，第二句说带上这个东西后决定不等了。"
        if purpose=="送礼" and "香水" in label:
            clues["情境"]="对方正接过礼物。说说自己希望若干年后，闻到这股香气时记起什么。要说到你我、时间和香水，不要祈使句，不凭空增加以前的故事。"
        for temperature in (.38,.63):
            line=_ask(llm,rules,json.dumps(clues,ensure_ascii=False),params,complete,reply,temperature,115).strip('“”"「」 ')
            patched=dict(draft,line=line)
            problems=check(patched)
            if not problems:return patched
            clues["退稿原因"]=problems
        return None
    for turn in range(3):
        t=fix_format(ask(editor,q,.32+turn*.08,390))
        errors=check(t)
        if not errors:break
        if turn==1:
            repaired=edit_line(t,errors)
            if repaired:
                t=repaired
                break
        q=user+"\n前稿："+json.dumps(t,ensure_ascii=False)+"\n修改："+"、".join(errors)
    else:
        candidate=t
        t=next((v for k,v in choices.items() if k in ("A","B") and not check(v)),None)
        if not t:t=edit_line(candidate,errors)
        if not t:
            plan["creative_note"]="情绪提案未通过，转商品口播复核。"+"/".join(errors)
            return ""
    if purpose=="送礼" and "香水" in label and not solo and not guide and not re.search("试香|闻香|闻一|喷[香洒一]|试喷|开盖|打开瓶盖",brief):
        for key,action in (("start","一方把未拆盖的礼物递向对方"),("turn","收礼人接过这瓶香水，低头端详"),("end","收礼人握住礼物，抬眼回应对方")):
            if re.search("闻|香气|嗅|喷|开盖|打开|鼻|凑近|拧|试香",t[key]):t[key]=action
        if not re.search("出镜|人物|演员|画面|独白|旁白",brief):plan["reason"]=""
    if purpose=="自己选择" and not talk:
        # Only the spoken sentence reaches the listener pass, not the strategy or the wish field.
        reviewer=("你是中文口语编辑。听一遍她讲给自己听的话，把营销术语和分析腔去干净。"
                  "用一个具体决定代替抽象结论。可以讲从前总等人陪，今天自己挑时间去做喜欢的事。"
                  "仅在简报支持时使用。商品在里面要有意义，不要用确认、证明、感觉、悦己、专属、仪式感。"
                  "不要复述简报，不写纯场景动作。保留商品名，原句自然可照旧。只输出成稿，不能超过上限。")
        prompt=json.dumps(dict(简报=clean,商品名=label,原句=t["line"],上限=hi),ensure_ascii=False)
        polished=_ask(llm,reviewer,prompt,params,complete,reply,.32,112).strip('“”"「」 ')
        changed=dict(t,line=polished)
        if not check(changed):t=changed
    if purpose=="自己选择" and "香水" in label and not guide and not solo and not re.search("闻一|喷|开盖|试香|闻香",brief):
        for key,action in (("start","准备出发时看一眼自己的香水"),("turn","轻轻把盖好的香水放在随身包里"),("end","带着包独自出发，视线转向眼前的目的地")):
            if re.search("嗅|闻|开盖|凑近|鼻|喷|闭眼|感受香|举至|试香|端详瓶口",t[key]):t[key]=action
    card["payoff"]=t["wish"][:60]
    if not guide and not re.search("先拍|最后拍|镜头顺序|一镜到底|不切镜|最后才",brief):
        for k,f in (("opening","start"),("proof","turn"),("finish","end")):
            if not solo or not re.search("她|他|手|人|拿|拧|喷|喝|开盖|举|走|取|递|放下",t[f]):card[k]=t[f][:64]
        plan["beat"]=" → ".join(card[x] for x in ("opening","proof","finish"))
    if re.search("无人出镜|无人物出镜|无出镜人物|没有出镜|全程无人|没有人物|无演员",plan.get("reason","")) and not solo:
        plan["reason"]=""
    plan["emotion"]=t["wish"][:60]
    plan["acting"]=t["voice"][:64]
    if purpose=="送礼" and not re.search("语气|声音|语速|男声|女声|口音|低沉|方言",clean):
        plan["acting"]="一对一把礼物递给对方，近距离自然说话，邀请处留半拍，最后几个字轻轻落下，不拖长。"
    elif purpose=="自己选择":
        plan["acting"]="像终于下了决心的内心独白，用正常音量，前半句干脆，后半句带一点笑意，别刻意断句。"
    elif re.search("下巴|抬头|点头|伸手|眼神|姿态|微笑着看|转过身",plan["acting"]):
        plan["acting"]="近距离说给一个人听，开头有主见但不斥责，短停后放松，重音落在自己的选择，不用播音腔。"
    return t["line"].strip('“”"')

def match_score(llm,prompt,plan,result,params,complete,reply,guide=None):
    m=re.search(r"(?m)^AD_SOUND_SETTINGS=(\{[^\n]*\})$",prompt)
    opts=json.loads(m[1]) if m else {}
    if opts.get("music") not in (None,"AUTO") or plan["music"]=="NONE" or plan["mode"]=="MUTE":return
    brief=prompt.partition("用户说明：")[2].split("\nAD_SOUND_SETTINGS=")[0]
    if re.search(r"无配乐|不要音乐|不要配乐|完全静音|只听|纯现场|仅环境声",brief):return
    if re.search("巴赫|莫扎特|萨蒂|贝多芬|欢乐颂|吉诺佩第|钢琴",brief):return
    role=("你是剪辑台的选曲师。仅从清单选一段已有音乐。按最终台词与情节的转折、动作速度、镜头密度、听众和人声选择，不能只按商品选。"
          "慢而自信与轻快可爱要区分。精确配乐偏好优先。不要写音乐或音符。只返回 JSON，字段 track 只有一个代号，why 用一句中文解释情节动作与配器的关系，variant 取 0 开头或 1 中段。"
          "主角轻声说话偏好留白，快速切换可用密集片段。给自己的安静和给两个人的回忆应该有区别。只从清单再挑两首不同且都适合的备选，放入 alternatives 数组，每项同样写 track, why, variant。每个 why 限二十字。分清工作后休息、步行听歌和时装展示的情绪，不要见轻盈就选同一首。清单："+json.dumps(CATALOG,ensure_ascii=False))
    scene=result.partition("detailed_description:")[2].split("overall_soundscape:")[0] or result[:1050]
    material=dict(brief=brief,emotion=plan.get("emotion",""),tone=plan.get("tone",""),mode=plan["mode"],
                  shots=scene[:1430],speech=opts.get("manual") or plan.get("copy") or plan.get("spoken") or re.findall(r"<d>(.*?)</d>",result),cuts=guide.get("times") if guide else None)
    data=_json(_ask(llm,role,json.dumps(material,ensure_ascii=False),params,complete,reply,.22,360))
    if not isinstance(data,dict):data={}
    if str(data.get("track","")).upper() not in CATALOG:
        if plan["music"] not in CATALOG:return
        data={"track":plan["music"]}
    forced=None
    # A specific timbre requested in the brief wins over the creative brief.
    for term,code in (("长笛","FLOW"),("单簧管","FRENCH"),("马林巴","RAG"),("大提琴","RUSH"),("圆舞曲","WALTZ"),("梦幻曲","DREAM"),("月光曲","MOON")):
        if term in brief and not re.search("(?:不要|不用|不想要|别用|无)"+term,brief):
            forced=code
            break
    if re.search("SATIE|BACH|CELLO|MOZART|JOY|配乐|钢琴|弦乐",plan.get("reason","")):
        plan["reason"]="".join(x for x in re.findall(r"[^，。；]+[，。；]?",plan["reason"]) if not re.search("SATIE|BACH|CELLO|MOZART|JOY|配乐|钢琴|弦乐",x)).strip("，")
    _rank_score(data,material,plan,forced,params.get("seed",0))

# Only codes of recent automatic choices, in memory. Never store prompts or identities.
from collections import deque
from threading import Lock
_recent_scores=deque(maxlen=4)
_score_lock=Lock()

def _rank_score(data,material,plan,forced,seed):
    import hashlib
    items=[data]+[x for x in (data.get("alternatives") or [])[:3] if isinstance(x,dict)] if isinstance(data.get("alternatives"),list) else [data]
    entries={}
    for item in items:
        code=str(item.get("track","")).strip().upper()
        if code in CATALOG and code not in entries:entries[code]=item
    if forced:
        entries={forced:{"why":"沿用简报明确指定的曲目或音色。"}}
    if not entries:return
    # A highly literal first choice can obscure other similarly suitable tracks.
    # Include gentle underscoring when narration carries a relaxed outdoor scene.
    if not forced and material["speech"] and re.search("轻松|放松|慢行|闲逛|散步|漫步",material["brief"]):
        entries.setdefault("FRENCH",dict(why="松弛的人声配较疏的单簧管与竖琴，保留停顿。"))
    context=" ".join(str(x) for x in (material["brief"],plan.get("beat",""),plan.get("concept",""),material["speech"]))
    # Only credit footsteps with evidence in the action or final shots. A
    # product category or an audience profile alone is not a walking scene.
    stage=" ".join(str(x) for x in (plan.get("beat",""),plan.get("concept",""),material.get("shots","")))
    physical_walk=bool(re.search(r"步伐|脚步|行走|迈步|走向|前行|小跑|\b(?:walks?|walking|strides?|steps?|footsteps|running)\b",stage,re.I))
    quiet_interior=bool(not physical_walk and re.search(r"客厅|起居|居家|室内|卧室|茶室|窗边|书房|living room|indoor|bedroom|interior",stage,re.I)
                        and re.search(r"静立|静置|轻抚|静物|停留|静坐|轻触|抚平|stands still|stationary|gently touch",stage,re.I)
                        and not re.search("动感|欢快|节奏感|明快|舞|激昂|运动|俏皮|活泼|澎湃",material["brief"]))
    if not forced and quiet_interior:
        entries.setdefault("FRENCH",dict(why="室内小幅动作，单簧管和竖琴留出观察细节的时间。"))
    features={
        "MOON":r"暖光|夜晚|下班|夜里|柔光|入夜|灯火|睡前|安眠|光晕|舒缓",
        "FLOW":r"海风|海边|清风|海面|微风|自由|清爽|海岸|飘动|轻松|自在",
        "DREAM":r"礼物|温情|回家|珍惜|温馨|家人|约会|纪念|相拥|送给",
        "FRENCH":r"独处|怀旧|想念|安静|沉静|清净|老街|回忆|阅读|静谧",
        "WALTZ":r"通勤|优雅|步伐|从容|大牌|脚步|自信|气场|跟鞋|时装",
        "MARCH":r"秩序|收纳|依次|整理|排列|效率|利落|组装|井然",
        "RAG":r"轻快|好玩|惊喜|玩笑|跳跃|俏皮|活泼|有趣|明快|小跑",
        "RUSH":r"冲刺|力量|爆发|速度|凌厉|竞速|动感|冲击|疾速|张力|锋利"}
    def jitter(key):return hashlib.sha256((str(seed)+key).encode()).digest()[0]/255
    with _score_lock:
        def value(k):
            n=len(set(re.findall(features[k],context)))
            fit=[4.0,3.3,2.9,2.6,2.5][min(4,list(entries).index(k))]+min(2.4,.85*n)
            recent=sum((2.9,1.65,.85,.48)[i] for i,(key,_) in enumerate(reversed(_recent_scores)) if key==k)
            if k=="FRENCH" and material["speech"] and re.search("轻松|放松|闲逛|慢行|漫步|散步",material["brief"]):fit+=2.4
            if quiet_interior:
                if k in ("WALTZ","MARCH","RUSH") and not n:fit-=2.2
                if k=="FRENCH":fit+=1.7
                if k=="MOON" and re.search("夜|晚|睡前|after dark|at night",stage,re.I):fit+=1.45
            if not physical_walk and re.search("脚步|步伐|走路|行走",str(entries[k].get("why",""))):fit-=1.6
            if n==0 and k in ("RAG","RUSH","MARCH"):fit-=2.1
            return fit-recent+.6*jitter(k)
        code=max(entries,key=value)
        item=entries[code]
        section=int(str(item.get("variant",int(jitter("part")>.5)))=="1")
        # The VO starts early. Prefer the take with a quieter 1–7.5 s interval
        # relative to its own tail. Only act above a meaningful 1.5 dB margin.
        # Measured from the shipped public-domain renders, not commercial audio.
        levels={"DREAM":(.64,4.08),"FLOW":(.36,1.52),"FRENCH":(1.34,1.54),"MARCH":(.04,.48),
                "MOON":(1.11,-3.52),"RAG":(-.11,-.95),"RUSH":(3.43,-.44),"WALTZ":(1.01,-1.73)}
        x,y=levels[code]
        if material["speech"] and abs(x-y)>1.5:section=int(y<x)
        elif material["speech"] and code in ("FLOW","FRENCH","MARCH","RAG"):section=1  # lower short-term swings under VO
        elif not material["speech"] and not forced:section=int(jitter("part")>.5)
        previous=next((v for k,v in reversed(_recent_scores) if k==code),None)
        if previous is not None:section=1-previous
        _recent_scores.append((code,section))
    if not physical_walk and re.search("脚步|步伐|走路|行走",str(item.get("why",""))):
        item=dict(item,why=CATALOG[code][2]+"衬托人物与商品的细节变化。")
    plan["music"]=code
    plan["section"]=section
    plan["selection"]=re.sub(r"[<>{}\n]","",str(item.get("why") or CATALOG[code][1]))[:84]
