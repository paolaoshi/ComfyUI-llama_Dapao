"""Two-pass product direction. Parse only a closed set of local sound choices."""
from pathlib import Path
import json
import re

SPEAKERS=("Serena","Vivian","Dylan","Uncle_fu","Eric")
TRACKS=("BACH","SATIE","JOY","MOZART","CELLO","NONE")+('MOON', 'FLOW', 'DREAM', 'FRENCH', 'WALTZ', 'RAG', 'MARCH', 'RUSH')

# Product films use a positive speech opt-in. Quoted copy is never a direction.
EMPTY_BRIEF = "根据主图和参考自主策划有声商品短片。"
def instructions(brief):
    return re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|<d>.*?</d>', ' ',brief,flags=re.S|re.I)

def speech_request(brief,opts):
    s=instructions(brief)
    s=re.sub(r"(?:不要|不用|没有|无需|别|禁止|不想要?|不需要|不加|不做|不带|取消|拒绝|去掉|不让|不许|不能|无|不)(?:任何|加|带|有|人|让|人物|男声|女声|带货|销售|中文|产品|商品|人声|人工|角色|模特|演员|广告|式的?|推销|的|\s)*(?:旁白|口播|台词|配音|说话|开口说|解说|介绍|讲解|独白|对白|对话|画外音|话外音|开口|人声|男声|女声|带货)", " ",s)
    if opts.get("manual"):return "VO"
    if opts.get("mode") in ("VO","ROOM","MUTE","TALK"):return opts["mode"]
    if re.search("无人声|不要人声|不需要人声|无配音|不要配音|不要任何人声|完整无声|只有环境声|只留现场声",instructions(brief)):return "ROOM"
    if re.search(r"亲口说|开口说|人物开口|出镜口播|对着镜头说|对口型|对嘴|同步对白|一问一答|两人对话|角色说|本人说|人物对白|演员说|出镜说|直接开口|本人开口|说给镜头|面对镜头说|问一句|回一句|对镜说|对镜头说|[她他]说[：:]|<d>",s):return "TALK"
    if re.search(r"画外音|话外音|旁白|解说|独白|配音|女声|男声|旁述|voice[ -]?over|narrat(?:e|ion)",s,re.I):return "VO"
    if re.search(r"口播|讲解|台词|对白|对话|说话|念出来|读出来|照读|朗读|按原话说|介绍一下|介绍产品|直播带货|种草推荐|口头推荐|说一句|说两句|说一段|说给|用普通话说|播报|给我念|说一说|讲述|为它配音|朋友推荐|帮我介绍|给大家介绍|介绍这款|介绍这支|念一遍|读一遍|来句|讲一讲|讲给|安利一下|推荐给大家|直播间|主播推荐|对镜推荐|第一人称分享|聊天式推荐|念一句|喊麦|吆喝|讲讲|spoken|dialogue",s,re.I):return "AUTO_SPEECH"
    if opts.get("speaker") in SPEAKERS and not re.search(r"不要旁白|无旁白|不要口播|不要配音|不说话",brief):return "VO"
    return "ROOM"

def cast(plan,brief,opts,card):
    """Use image-grounded category & intended listener, never a dialect by lottery."""
    s=instructions(brief)
    audience=plan.get("audience") or card.get("buyer","")
    product=" ".join((plan.get("product",""),card.get("product",""),plan.get("fact",""),s))
    soft_goods=bool(re.search(r"护肤|美妆|精华[液露油]?|眼霜|面霜|面膜|粉底|口红|唇[釉膏彩]|彩妆|睫毛|腮红|卸妆|爽肤|滴管瓶|serum|skincare|cosmetic",product,re.I))
    bright=bool(re.search("年轻|明快|清亮|利落|活力|御姐|清脆|运动|干练|明亮",s+" "+plan.get("tone","")))
    allowed=re.sub(r"(?:不要|不用|无|别用|别|拒绝|禁止|不需要)(?:用|有|带)?(?:地方|北京|京腔|四川|东北|川味|成都|川话|[男女]声)(?:口音|方言|话)?","",s)
    selected=opts.get("speaker")
    if selected in SPEAKERS:
        choice,why=selected,"手选音色"
    elif re.search(r"(?:用|说|要|来个|换成)?(?:四川话|四川方言|四川口音|川话|川味男声|成都话)",allowed):
        choice,why="Eric","指定四川话"
    elif re.search(r"北京话|北京方言|北京口音|京腔|京味男声",allowed):
        choice,why="Dylan","指定北京话"
    elif re.search(r"男声|男音|男(?:性|生|士)(?:旁白|配音|来讲)|男友[的视角]*旁白",allowed) or re.search("不要女声|不用女声",s):
        choice,why="Uncle_fu","指定男性叙述"
    elif re.search(r"女声|女音|女(?:性|生|士)(?:旁白|配音|来讲)",allowed) or re.search("不要男声|不用男声",s):
        choice,why="Vivian" if bright else "Serena","指定女性叙述"
    elif re.search("男士专用|男性专用|男士护肤|男用|男款|男士剃须|男士香水|男士用户|男性用户|男士受众|面向男性|男士为主|男生自用|男朋友视角",s+" "+product+" "+audience):
        choice,why="Uncle_fu","面向男性使用者"
    elif soft_goods or re.search("女性|女款|女士|女生|御姐|女用|女性为主",s+" "+audience):
        choice,why="Vivian" if bright else "Serena","按品类与主要使用者选择女声"
    elif plan["speaker"] in ("Dylan","Eric","Uncle_fu"):
        choice,why="Uncle_fu","按叙述角色选沉稳男声"
    else:
        choice,why=plan["speaker"],"按商品气质与叙述角色选择"
    plan["speaker"]=choice
    if plan["mode"] not in ("TALK","VO"):return
    if not plan["foreign"]:
        if choice in ("Dylan","Eric") and plan["mode"]=="VO":
            delivery="自然北京话" if choice=="Dylan" else "自然四川话"
        elif plan["mode"]=="TALK" and re.search("四川话|北京话|川话|粤语|方言|京腔",allowed):
            delivery="遵循指定口音"
        else:delivery="标准普通话，发音清晰，不带地方口音，不刻意儿化"
        tone=opts.get("tone") or plan["tone"]
        if delivery.startswith("标准") and not opts.get("tone"):
            tone=re.sub(r"[^，。；]*(?:东北|方言|口音|京味|儿化|川味|京腔|北京话|四川话)[^，。；]*[，。；]?","",tone)
        if plan["mode"]=="VO" and not opts.get("tone"):
            # A lengthy direction containing stage blocking and negative cues can
            # induce the 1.7B speaker to pause between individual characters.
            if re.search("低沉|沉稳|专业|权威",s):acting="沉稳从容"
            elif re.search("温柔|轻柔|温暖|细腻",s):acting="温柔自然"
            elif re.search("明快|干练|利落|活力|清亮",s):acting="明快利落"
            elif re.search("轻松|轻快|自在|愉快|松弛|开心|随性|欢快",s):acting="轻松带笑，像和身旁的朋友聊天"
            elif soft_goods or re.search("温柔|柔和|安静|亲密|轻柔|温暖|舒缓",tone):acting="温柔自然"
            elif bright:acting="明快利落"
            else:acting="从容自然"
            if re.search("语速慢|慢速|慢一点|耳语|低声|小声|语速快|快速|快一点|重音|停顿",s):
                acting=tone[:34]
            plan["tone"]=delivery.split("，")[0]+"，"+acting+"，日常语速，连贯说完整句。"
        else:
            plan["tone"]=delivery+"。"+tone
    plan["reason"]=why if plan["mode"]=="VO" else "人物按出镜角色说话，口型与台词同步。"

def normalize(raw,brief,options):
    try:
        start=raw.index("{")
        data=json.JSONDecoder().raw_decode(raw[start:])[0]
        if not isinstance(data,dict):
            data={}
    except ValueError:
        data={}
    def clean(key,limit):
        return re.sub(r"[\r\n<>]","",str(data.get(key) or ""))[:limit].strip()
    speaker=next((s for s in SPEAKERS if s.lower()==clean("speaker",16).lower()),None)
    mode=clean("mode",10).upper()
    music=clean("music",10).upper()
    if mode not in ("TALK","VO","ROOM"):
        mode="TALK" if re.search("本人推荐|面对镜头|对着镜头|第一人称分享|现场推荐|角色对话",brief) else "VO"
    # Ignore directives quoted inside a locked line.
    s=re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"','',brief)
    # Explicit denials apply only to the named channel, not to the complete soundtrack.
    clean_s=re.sub(r"(?:不要|不能|拒绝|不是|别|不用|取消|不想|不)(?:全片|完全|全程)?(?:静音|无声|无配乐|无旁白)","保留声音",s)
    mute=bool(re.search(r"完全无声|(?:全片|全程|整段)?静音|无声视频|不要任何声音|所有声音关掉",clean_s))
    suppress=re.search(r"(?:不要|不用|不需要|别让|不让|别|禁止|不)(?:人物|角色|演员|她|他)?(?:开口|说话|亲口说|对嘴|对口型|口播|对白)",s)
    talk=re.search(r"对口型|对嘴|出镜说|出镜口播|人物开口|本人说|同步对白|面对镜头说|角色说|人物对白|开口说|直接开口|亲口说|本人开口|对着镜头说|自己说|原声对白|一问一答|一人问|直接说|两人对话",s)
    no_narration=re.search(r"无旁白|不要旁白|取消旁白|不需要旁白|不加旁白|不用旁白",clean_s)
    only_room=re.search(r"(?:只(?:要|留|听|有|需要|保留)|仅(?:需|保留|有)?|纯)(?:自然)?(?:环境(?:音|声)|现场声|拟音)|只听.{1,18}声音",s)
    no_human=re.search(r"无人声|不要人声|无配音|不加人声|不要任何人声|不需要人声",s)
    if talk and not suppress:mode="TALK"
    elif re.search("不开口|不说话|画外音|话外音|独白|不要对口型|不要对白|不对嘴|解说|旁白|台词.{0,12}(?:原样|不改|按这|不能改|逐字)",s) and not no_narration:
        mode="VO"
    if options.get("mode") in ("TALK","VO","ROOM","MUTE"):
        mode=options["mode"]
    if options.get("manual"):mode="VO"
    if no_human or (only_room and not (talk and not suppress)) or (no_narration and mode!="TALK"):
        mode="ROOM"
    if "纯展示" in s and not re.search("解说|旁白|开口|画外音|人声",s) and not options.get("manual"):mode="ROOM"
    if suppress and mode=="TALK":mode="ROOM" if no_narration else "VO"
    if mute:mode="MUTE"
    elif mode=="MUTE" and "保留声音" in clean_s:mode="VO"
    if music not in TRACKS:
        music="NONE"
    bright=bool(re.search("年轻|青年|利落|清亮|明亮|清脆|活力|运动",s))
    speaker=speaker or ("Vivian" if bright else "Serena")
    request=speech_request(brief,options)
    if mode!="MUTE" and not (no_human or (only_room and not talk)):
        if request=="ROOM":mode="ROOM"
        elif request=="TALK" and not suppress:mode="TALK"
        elif request=="VO" and not no_narration:mode="VO"
        elif request=="AUTO_SPEECH" and mode=="ROOM" and not no_narration:mode="VO"
    if mode=="ROOM" and music=="NONE" and brief.strip()==EMPTY_BRIEF:
        music="FLOW"
    if options.get("music") in TRACKS:
        music=options["music"]
    no_music=re.search(r"无(?:背景)?(?:音乐|配乐|BGM)|(?:别再|别|不要|禁用|关闭|取消|不加|不用|去掉|不需要|不要加|不要放|不放|禁止|关掉)(?:再|加|配|放|要|任何|背景|口播和|人声和|旁白和|加上)*(?:音乐|配乐|BGM)|纯人声|no music",clean_s,re.I)
    if mode=="MUTE" or no_music or (only_room and not re.search("和配乐|有配乐|加配乐|加音乐|和音乐",s)):
        music="NONE"
    tone=options.get("tone") or clean("tone",80) or ("节奏明快，动作后略停，结尾干净。" if bright else "像面对熟人说话，重音自然，收住尾音。")
    return dict(treatment=clean("treatment",20),concept=clean("concept",95),product=clean("product",36),audience=clean("audience",42),fact=clean("fact",100),need=clean("need",100),mode=mode,speaker=speaker,music=music,tone=tone,beat=clean("beat",100),reason=clean("reason",60),foreign=bool(re.search("英文|英语|日语|日文|韩语|外语|English|Japanese",s,re.I)),fallback=not bool(data))

def dialogue_issues(result,plan):
    if plan["mode"] in ("ROOM","MUTE") and re.search(r"<d>|<dialogue>|speaks? (?:directly|to camera)|says? [\x22“]",result,re.I):
        return ["Product image film. Remove dialogue tags, speaking, lip movements, voiceover and singing. Retain synchronous physical sounds only. Set voiceover_cn to NONE."]
    if plan["mode"]!="TALK":
        return []
    spoken=re.findall(r"<d>(.*?)</d>",result,re.I|re.S)
    free=re.sub(r"<d>.*?</d>","",result,flags=re.I|re.S)
    issues=[]
    if plan.get("qa") and (len(spoken)!=2 or not re.search(r"[?？]|吗|呢|怎么|什么|谁|几[个次]|哪|是不是|有没有|要不要|为何|多少|能不能|可不可以|难道", spoken[0])):
        issues.append("Rewrite as exactly TWO dialogue tags in order. The first speaker asks a concrete question about the featured product ending with ？. The other person answers that question. No generic slogans.")
    if not (1<=len(spoken)<=2):
        issues.append("Use one line for the lead, plus one short reply only if required. Enclose each separate spoken line in its own <d>中文台词</d> tag.")
    if re.search(r"""(?:asks?|says?|shouts?|whispers?|replies|speaks?|calls?(?: out)?|yells?|answers?|heard|off[ -]screen voice)\s*[:,]?\s*["'“‘]""",free,re.I):
        issues.append("Do not use quotation marks for speech. Translate the off-camera line into natural Mandarin inside <d> tags. No untagged speech.")
    if not plan.get("foreign") and any(not re.search(r"[\u3400-\u9fff]",x) for x in spoken):
        issues.append("All dialogue must be in Mandarin Chinese, including the off-screen speaker.")
    return issues

def guide(plan,duration,options):
    mode=plan["mode"]
    rule={
        "ROOM":"现场声，人物不开口，禁止对白。voiceover_cn 填 NONE。",
        "MUTE":"完全静音，人物不开口，无对白。voiceover_cn 填 NONE。",
        "TALK":f"片中人物正面朝向听者，先抬眼，在嘴部无遮挡的一段里只说一次普通话，detailed_description 中主角用一处 <d>中文台词</d>，如简报确有第二人问话可再用一处。画外朋友问话也要独立标明说话人且用 <d>中文问句</d>，所有对白必须只写在标签内，绝不在英语镜头描述中用引号写台词，约{max(5,int(duration*1.35))}个字以内。明确说话者、对象、口型、开口秒数，开口期间不切镜不喝水。overall_soundscape 用英文描述该声线气息和尾音。voiceover_cn 填 NONE。",
        "VO":f"独立画外音，人物不开口，不得写任何 <d>。voiceover_cn 写{max(6,int(duration*1.9))}到{max(10,int(duration*2.7))}个字的自然中文广告独白，给动作留白。"
    }[mode]
    if mode=="TALK" and not plan["foreign"]:
        rule+="全部对白含画外音一律中文，每人一句，不准插入英语。若用户锁台词则只写这一处，其他人用敲门声或动作表示。"
    if options.get("manual"):
        rule+="用户已指定整段独立旁白，按此规划节奏："+options["manual"]
    return (rule+"\n声音表演："+plan['tone']+"\n镜头节拍："+plan["beat"]+
            "\n人物开口时按角色气质设计声线。现场与拟音贴动作，non_diegetic_music 必须填 None。所有配乐由外部已选定的公版片段处理。用户指定台词不变。")



# A visible body or package is not evidence of weight, certification or performance.
_CLAIMS=re.compile(r"直接插线|即插即充|直接充电|插线充电|自带充电|内置电池|不再缠|永不缠|绝不打结|更出片|更上镜|张张出片|琥珀香水|廉价|掉价|拿不出手|太土|没档次|虚头巴脑|你就赢了|理直了|高定|私人定制|独家定制|手工定制|高端定制|限量版|金属的凉意|冰凉的玻璃|热汤|浓汤|热茶|热咖啡|热水|冰水|热饮|沸水|温水|冰饮|果汁|冷饮|温热|恒温|保温|防水|防汗|防摔|零糖|无糖|有机|纯天然|抗菌|持妆|不脱色|不沾杯|不粘杯|静音机芯|长效|续航|百分之|[0-9]+(?:小时|天|分钟|℃|%)|轻得(?:像|仿佛)[^，。！？,；]{0,7}|轻如[^，。！？,；]{1,3}|轻若无物|毫无重量|几乎没有重量|零负担|不压肩|重量仅|无感佩戴|[0-9]+(?:\.\d+)?\s*(?:公斤|克|千克|kg|g\b|毫升|ml\b|mAh|元|折)|零延迟|全网最低|百分百|全网第一|终身保修|限量发售|包邮|买一送一|全天持久|一整天不.{1,3}|持香.{0,2}(?:小时|整天|全天)|不掉色|不漏水|滴水不漏",re.I)
def unsupported(line,brief):
    bad=[x for x in _CLAIMS.findall(line) if x.lower() not in brief.lower()]
    bad.extend(x for x in re.findall(r"一步到位|一步搞定|替代整套|一瓶搞定|精[确准]控量|精准用量|一滴见效|单手滴取|修复屏障|美白淡斑|抗衰老",line) if x not in brief)
    rest=line
    # A discount on item two must never become a discount on the pair.
    for clause in re.findall(r"第[二三两23](?:件|个|瓶|盒|份|包|杯|罐)(?:半价|[0-9一二三四五六七八九]+折)|买一送一|满\d+减\d+",brief):
        rest=rest.replace(clause,"",1)
    if "半价" not in brief or "第二件半价" in brief:
        bad.extend(re.findall(r"半价",rest))
    bad.extend(x for x in re.findall(r"[一二三四五六七八九]+折|五折|两件一件价|全场优惠|免单|买二送一|第二件免费|立省\d+|限时抢购",rest) if x not in brief)
    return list(dict.fromkeys(bad))

def text_free(brief):
    return bool(re.search(r"(?:不要|不加|不许|不得|禁止|不出现|去掉|无|别加|不要有)(?:任何|出现|加|有|额外|叠加|画面上|画面|屏幕上|屏幕|上屏|的|显示|生成|添加|写)*(?:字[幕样]|文[字案]|字卡|字效|字|标语|贴纸)|不[要许]?上字|no (?:on.screen )?text",brief,re.I))

def overlay_issues(body,brief):
    if not text_free(brief):
        return []
    visual=re.split(r"(?im)^\s*(?:overall_soundscape|non_diegetic_music|voiceover_cn)\s*[:：]",body,maxsplit=1)[0]
    visual=re.sub(r"<d>.*?</d>","",visual,flags=re.S|re.I)
    visual=re.sub(r"(?i)\b(?:no|without|avoid|free of)\s+(?:any )?(?:subtitles?|text|graphics|captions?|on.screen text|overlays?)\b","",visual)
    visual=re.sub(r"(?i)\b(?:label|tag)\s+(?:that )?reads\s+[\u201c\x22'][a-z0-9 ._-]+[\u201d\x22']","",visual)
    if re.search(r"(?:digital |on.screen )?(?:shopping cart interface|activity tag|promotional (?:label|tag|text|graphic)|discount (?:tag|label|sticker|banner)|price overlay|text overlay|overlay text|animated text|title card|superimposed text)|\b(?:text|caption|subtitle|banner|tag|label)\s+(?:appears|reads|reading|pops|that reads|shows|displays)|购物车界面|浮现.{0,3}字|促销贴纸|活动标签|第二件半价",visual,re.I):
        return ["只返完整修订版。用户禁止画面文字。全片仅拍真实场景下的商品。删除所有屏幕、界面、价格标签、字幕、促销图形及其提示音，包括 summary。优惠只能在语音里，原包装照图保留。"]
    return []

def separate_promotion(content,brief,plan):
    """Once the narration is locked, the camera doesn't need the price string."""
    if not (plan.get("mode")=="VO" and plan.get("copy") and text_free(brief) and isinstance(content,list)):
        return content
    sale=r"(双十一|双11|双十二|双12|618|第[二三两23](?:件|个|瓶|盒|份|包|杯|罐)(?:半价|[0-9一二三四五六七八九]+折)|买一送一|满\d+减\d+)"
    if not re.search(sale,brief):return content
    parts=[]
    for x in content:
        if isinstance(x,dict) and x.get("type")=="text":
            t=x["text"].replace(plan["copy"],"另轨独立旁白")
            t=re.sub(sale,"",t)
            parts.append(dict(x,text=t))
        else:
            parts.append(x)
    parts.append({"type":"text","text":"配音将由下游节点独立完成，本次只拍实物实景。仅保留商品原有印刷。镜头只表现为什么需要这件商品。voiceover_cn 写 NONE 即可，不安排屏幕，声音只保留现场拟音。"})
    return parts

def clean_beats(card,brief):
    if not text_free(brief):
        return
    for k,beat in (("opening","在实景中先拍清主商品"),("proof","推进到实物上与用途有关的一处细节"),("finish","回到实物全貌，环境自然入镜")):
        if re.search("购物车|屏幕|标签|第二件半价|价格|界面|立减|弹窗|字卡|字幕|优惠券|促销|半价|数字|文字|折扣",card.get(k,"")):
            card[k]=beat

def copy_problems(body,plan,prompt):
    brief=prompt.partition("用户说明：")[2].split("\nAD_SOUND_SETTINGS=")[0]
    if plan.get("manual") or re.search(r"逐字|原话|原样|不改|不能改|照读|按这|一字不",brief):
        return []
    if plan["mode"]=="VO":
        line=plan.get("copy") or re.split(r"(?im)^\s*voiceover_cn\s*[:：]",body,maxsplit=1)[-1]
    elif plan["mode"]=="TALK":
        line=" ".join(re.findall(r"<d>(.*?)</d>",body,re.S|re.I))
    else:return []
    bad=unsupported(line,brief)
    if plan.get("brand_voice") and re.search("电热水壶|电水壶|烧水壶|热水壶|烧水器",str(plan.get("product",""))+brief):
        bad=[x for x in bad if x!="热水"]
    return ["中文台词中删除没有依据的承诺或数字："+",".join(bad)+"。只写可见动作与日常使用场景，不引入其他卖点。"] if bad else []

def visible_copy_conflict(line,brief):
    # Check automatic VO in a no-actor shoot, never rewrite a customer's locked text.
    physical=r"指尖|手指|手掌|手心|掌心|双手|手背|唇边|嘴角|侧脸|抬眼|低头|握在|捧起|伸手|握住|端起|举起|拿起|放下杯|对镜|递给"
    return any(m not in brief for m in re.findall(physical,line))

def _copy(llm,skill,brief,plan,duration,params,complete,reply,product_only=False):
    short=duration<=8 and not plan.get('foreign')
    limit=max(7,round(float(duration)*(1.9 if short else 2.65)))
    target=max(5,round(float(duration)*1.45))
    fields=("fact","need","tone","beat")
    if plan.get("brand_voice"):
        fields=("product","fact","audience","concept")
        target=max(5,round(duration*1.12))
        limit=max(8,round(duration*1.85))
    context=json.dumps({k:plan.get(k,"") for k in fields},ensure_ascii=False)
    instruction=(f"片长{duration}秒，建议{target}至{limit}个汉字。"
                 f"实物观察和情境：{context}\n用户简报（优先）：{brief}")
    if plan.get("brand_voice"):
        instruction+=" 品牌声音，只写一句自然独白，把具体日常时刻与商品用法连起来。去掉问题式卖货开头、假想痛点、功能清单、竞品和催促购买。不要编造剂量、气味、承诺功效或替代整套用品。"
    terms=re.findall(r"(?:断电|过热|过压|过载|过流|漏电|短路|防干烧|防烫|防水|防滑|防撞|温控)自?保护|自动断电|主动降噪|智能恒温|防干烧|一键开合|无线充电|双层隔热",instructions(brief))
    require_term=bool(terms and limit>=12 and not re.search("不要|不提|不说|无需|不用|避免|禁止|别提",brief))
    if plan.get("brand_voice"):
        if duration>=9 and not plan.get("foreign"):
            edited=_brand_edit(llm,skill,brief,plan,duration,params,complete,reply,product_only,terms if require_term else [])
            if edited:
                plan["beat"]=plan.get("beat","")+" · 旁白短稿复核"
                return edited
            # Retries get the same pared-down context and style checks as the first round.
            target=max(8,round(duration*.8))
            limit=min(26,round(duration*1.7))
            instruction=f"简报：{brief}。只写{target}到{limit}字的第一人称短句，最多一个停顿，不报地点、款式或颜色，不念镜头或姿势。直说自己重视的选择，给观众留一点想象。"
            instruction+=brand_anchor(plan.get("product",""),brief)[0]
        if require_term:
            instruction+=" 正文必须逐字包含以下原始功能名中的一种，只出现一次："+ "、".join(dict.fromkeys(terms))+"。用日常语言承接简报的情感落点，简短收住。"
        instruction+=" 面向有明确功能的品牌广告，若简报给了关键功能，保留其准确用词，让后半句落到日常中人在意的事。不能改写技术原理、推断功能触发条件或承诺可无人看管。删掉同义反复、操作建议、报幕和生造的夸张比喻。"
    if product_only:
        instruction+=" 纯商品片。画面不会出现人、手或使用演示。不念包装外观清单，不讲画面中不存在的人物动作，不臆测听众情绪低落。只谈这件东西适合的生活片刻和选择的理由。"
    if short:
        instruction+=" 短片只说一个自然短句，最多一个停顿，不念未指定的英文品牌名、字母或型号，保留用户要求的原话。"
    messages=[{"role":"system","content":skill.read_text(encoding="utf8")},
              {"role":"user","content":instruction}]
    best=""
    # Repeated corrections can anchor the writer to an invented action.
    # Only start a clean draft when all regular candidates were rejected.
    retry_brand=bool(plan.get("brand_voice") and plan.get("visual",{}).get("refs"))
    for attempt in range(5 if retry_brand else 3):
        if attempt==3:
            if best:return best
            evidence=json.dumps({"受众":plan.get("audience","")},ensure_ascii=False)
            fresh=(f"用户原话：{brief}。商品及受众：{evidence}。"
                   f"一条品牌广告，请写一句{target}至{limit}字的自然独白。仅输出朗读原句。"
                   "写出这个人为什么会在此刻选择这件商品，用一个具体的生活感受和产品形成联系。"
                   "用第一人称说出用户在意的选择。不要提具体地点、天气、交通、手势、动作或镜头，不杜撰功能、成分或功效。")
            if require_term:fresh+=" 原文保留其中一个功能名："+"、".join(dict.fromkeys(terms))
            messages=[messages[0],{"role":"user","content":fresh}]
        response,_=complete(llm,messages,{**params,"temperature":.57 if attempt==0 else .26,"max_tokens":210})
        line=reply(response).strip().strip('“”"「」 ')
        line=re.sub(r'^(?:voiceover_cn|旁白|文案|画外音)\s*[:：]\s*','',line,flags=re.I)
        count=len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]",line))
        if product_only and visible_copy_conflict(line,brief):
            messages.extend([{"role":"assistant","content":line},{"role":"user","content":"删去手部、身体和未拍摄的人物动作。写使用场合和这件商品在场的理由。只输出自然口语正文。"}])
            continue
        if short and (count>limit or any(word not in brief for word in re.findall(r"[a-zA-Z]+",line)) or len(re.findall("[，、,。？！？…]",line.rstrip("。！？")))>1):
            messages.extend([{"role":"assistant","content":line},{"role":"user","content":f"只说一个短句，至多{limit}字，不读英文标签，不虚构事实。只输出正文。"}])
            continue
        if (0<count<=limit+3 and (plan.get("foreign") or re.search(r"[\u3400-\u9fff]",line))
            and not re.search(r"[<>{}#\n\[\]【】]|AD_SOUND|^(?:NONE|方案|版本|选项)|[（(].*?[）)]",line,re.I)):
            # Never treat the inferred purchase motive as evidence of product properties.
            missing=unsupported(line,brief)
            if plan.get("brand_voice") and not require_term and duration>=9:
                cue,anchor=brand_anchor(plan.get("product",""),brief)
                if anchor and not re.search(anchor,line):missing.append(cue)
            if plan.get("brand_voice") and (editorial_fault(line,brief) or (duration>=9 and len(re.findall("[，。；、,]",line.rstrip("。")))>1)):
                missing.append("去掉抽象口号、量词加颜色和重复确认，用商品的自然简称和一句有余味的话。")
            if plan.get("brand_voice") and plan.get("visual",{}).get("refs"):
                from .ad_refs import voice_notes
                missing.extend(voice_notes(line,plan["visual"],brief))
            if plan.get("brand_voice"):
                if re.search("电热水壶|电水壶|烧水壶|热水壶|烧水器",str(plan.get("product",""))+brief):
                    missing=[x for x in missing if x!="热水"]
                if require_term and not any(t in line for t in terms):
                    missing.append("沿用简报中一个关键功能的准确名称："+"、".join(dict.fromkeys(terms))+"，不自行解释触发条件")
                if re.search("电水壶|电热|电器|断电|电磁炉|电饭",brief+str(plan.get("product",""))) and re.search("停火|熄火|关火|明火|火候|炉火|看火|不用守|不用管|无人看管|放心离开|突然断电|停电时",line):
                    missing.append("电器不是燃气具，禁止编造停电情境或暗示可以离开无人照看")
            if plan.get("brand_voice") and re.search(r"还在|[？?]|是不是|怕不够|只带它|只带这|省得|一瓶就|一招|替代|再也不|不用再|买它|赶快|马上下单",line):
                missing.append("改为无推销的品牌自述，不提问、不制造痛点、不替代其他物品")
            cliches=[x for x in ("刚好接住","接住疲惫","接住情绪","恰到好处") if x in line and x not in brief]
            if re.search(r"愿.{0,9}陪你.{0,7}每一|陪你度过每|每一个宁静的|每一刻都值得",line) and line not in brief:
                cliches.append("通用祝愿")
            if cliches:
                messages.extend([{"role":"assistant","content":line},{"role":"user","content":"删去套话，用真实使用动作收尾。仅输出朗读正文。"}]);continue
            if not missing and count>=max(4,int(target*.72)):
                best=line
            if not missing and (count>=target or plan.get("foreign")):
                if attempt or plan.get("foreign"):
                    return line
                best=line
            correction=("按以下意见修订，未在简报提供的功效、参数或内容物删去，明确要求保留的原词不要删："+ "；".join(missing)) if missing else "检查商品是否真的参与故事，句意有无跳跃，换成别的商品后还能否通用。若口语、事实、字数全通过就保留原话。"
        else:
            correction="格式或篇幅不合格。"
        messages.append({"role":"assistant","content":line})
        messages.append({"role":"user","content":f"作为终审，{correction} 仅按原始简报和可见事实定稿，别编出画面之外的性能、温度、成分或内容物。根据本品的基本用途把话说给一个人听。必须{target}至{limit}字，只有一段朗读正文。"})
    return best

def pacing(plan,options,brief,shots):
    """Break the soft-piano default only with concrete edit or action evidence."""
    if options.get("music") in TRACKS or plan["music"] not in ("SATIE","MOZART"):
        return
    if re.search("萨蒂|钢琴|莫扎特|童趣|儿歌|童年|孩子|亲子|婴|宝宝|摇篮|儿童|小朋友|幼儿|幼稚|童话|童真",brief):
        return
    context=brief+" "+plan.get("need","")+" "+plan.get("beat","")
    moving=re.search("出发|旅行|旅拍|出游|出门|通勤|赶车|高峰|骑行|步行|沿街|旅途|街拍|跑步|健身|运动|电车|地铁",context)
    accent=re.search("抓拍|快门|掏出|按下|走动|赶路|跑|脚步|转身|进站|握住|驶过|取出|拿起|停下|抬起|奔向",context)
    reserved=re.search("安静|静谧|舒缓|慢节奏|柔和|怀旧|思念|独处|回忆|独白|指定配乐|配乐用",brief)
    moves=shots.get("notes",[]) if shots else []
    pace=sum(bool(re.search(r"push in|pull back|track(?:s|ing)? |tighten framing|slide|pan(?:s|ning)? ",n,re.I)) for n in moves)
    if pace>=2 and len(moves)>=3:
        plan["music"]="CELLO" if plan["mode"]=="ROOM" or re.search("蓄力|力量|低沉|暗调|张力|冷峻",brief) else "BACH"
        plan["reason"]+=" 白模多段运动，以连续乐句连接镜头。"
    elif moving and accent and not reserved:
        if re.search("赶车|高峰|奔跑|登顶|跑步|健身|骑行|冲刺",context):
            plan["music"]="CELLO"
            plan["reason"]+=" 行进有张力，选低弦推动。"
        else:
            plan["music"]="BACH"
            plan["reason"]+=" 移动中有动作落点，配乐跟随步伐。"
    elif plan["music"]=="MOZART" and re.search("通勤|旅行|旅拍|街头|商务|职场|专业|成人|街景|出差|街角",brief+plan.get("need","")):
        plan["music"]="BACH"
        plan["reason"]+=" 日常移动场景优先流动感。"

FILM_GUIDE="""这是产品品牌形象片，不主动介绍卖点。对白与旁白一律关闭，voiceover_cn 填 NONE，不写 <d>。标语和包装字不能转成朗读或浮字。禁止歌声与人群交谈。音乐由混音节点处理，non_diegetic_music 填 None。
从主图找一处最有辨识度的形状和一种真实的光学变化，建立与产品匹配的布景和空间尺度。镜头有明确起止，避免全程匀速转台、静态幻灯片。根据本片拍法来安排镜头和节奏，不套固定景别顺序。除非有指定调度，末尾约两秒让观众看清商品全貌和原标识。透明物表现折射和边缘，金属用条形反射，织物用掠射光。只用适合实物的做法。白模、用户指定运镜与一镜到底优先。
仅有主图且用户未要求人物或使用动作时保持物件结构、标识、比例、开合与支撑面，镜头和光移动，不让商品自行变形、拆解、喷洒或悬浮。不要凭空加刻度、功效、成分、使用情节或时钟。指定人物可无声演绎，给商品留清晰独立镜头。声音只为画面中真实发生的动作或空间服务。"""

def decide(llm,prompt,content,params,complete,reply,duration,shots=None,product_only=False,single_still=False,multi_still=False):
    matches=re.search(r'(?m)^AD_SOUND_SETTINGS=(\{[^\n]*\})$',prompt)
    options=json.loads(matches[1]) if matches else {}
    brief=prompt.partition("用户说明：")[2].split("\nAD_SOUND_SETTINGS=")[0] or prompt
    skill=Path(__file__).with_name("custom_skills")/"h3-product-commercial"/"sound-director"/"SKILL.md"
    card={}
    request=speech_request(brief,options)
    image_film=request in ("ROOM","MUTE")
    from .ad_scene import scene_plan,direction
    from .ad_montage import plan_montage, PREMIUM, SALES, CUSTOM
    raw=brief.strip()
    blank=not raw or raw==EMPTY_BRIEF
    premium=bool(PREMIUM.search(instructions(raw)))
    allow_board=single_still and not shots and duration>=8 and request in ("ROOM","MUTE","VO") and not options.get("manual")
    visual={}
    if multi_still and not shots and request in ("VO","ROOM","MUTE") and not re.search("提示词不[能许]?改|逐字|严格按|原样输出|照读",raw):
        from .ad_refs import plan as plan_references
        visual=plan_references(llm,brief,content,params,complete,reply,duration,product_only)
    if not visual:
        visual=scene_plan(llm,brief,content,params,complete,reply,product_only,shots,duration)
    if allow_board and (blank or (premium and not CUSTOM.search(raw) and not SALES.search(raw) and visual.get("cast")=="OBJECT" and not re.search("场景|背景|指定|只要|不要|不许|禁止|不能|不出现|不改|原样|逐字|仅限|保留|必须|精准",raw))):
        visual=plan_montage(llm,"" if blank else raw,content,params,complete,reply,duration)
    acted=visual.get("cast") in ("CAST","HANDS")
    # A request for narration alone does not imply a direct-response ad.
    sales=bool(re.search(r"带货|种草|叫卖|优惠|促销|折扣|直播|下单|限时|推荐|卖点|导购|讲解|口播|介绍|安利|价格",instructions(brief)))
    if premium and not SALES.search(instructions(brief)):
        sales=False
    if re.search(r"不(?:要|用|做|想|加)?(?:硬广|销售|带货|推销|口播)",instructions(brief)):
        sales=False
    brand_vo=request=="VO" and not sales and not options.get("manual") and not re.search("逐字|原话|原样|不改|不能改|照读|按这|一字不|别改|英文|日语|韩语|英语|外语",brief)
    if brand_vo and visual and single_still and not shots and re.search("断电|温控|过热|保护",raw) and not re.search("指示灯|指示光|灯色|显示屏|红灯|绿灯|LED",raw,re.I):
        visual["no_indicators"]=True
        for field in ("action","change","camera","place"):
            if re.search("指示灯|指示光|灯色|显示屏|红灯|绿灯|LED|熄灭|亮起",visual.get(field,""),re.I):
                visual[field]=""
    if matches and content and not image_film and not brand_vo:
        from .ad_pitch import strategy,performance,pitch,LOCK
        if not LOCK.search(brief) and not options.get("manual") and not re.search("英文|日语|韩语|英语|外语",brief):
            card=strategy(llm,brief,content,params,complete,reply,product_only)
    if card and re.search("包|收纳|盒|整理",card["product"]) and not re.search("充电功能|支持充电|供电|内置电池|充电宝|电源接口",brief):
        for key in ("payoff","opening","proof","finish"):
            if re.search("插线|直接充|充电功能|插电|给.{1,8}充电|免插|供电|不再缠|绝不打结",card[key]):
                card[key]=card["evidence"] if key!="payoff" else "把需要的物件分开放，找起来更方便"
    clean_beats(card,brief)
    sound_content=list(content)
    if visual:
        sound_content.append({"type":"text","text":"先服从原始简报及以下画面策划，音色与摄影分别决定。"+direction(visual)})
    if image_film and acted:
        sound_content.append({"type":"text","text":"mode=ROOM，无口播的人物表演。按角色的使用动作、环境变化、运动强弱和转折选择既有公版曲目及现场声；不要仅凭商品图把本片改成静物拍摄。"})
    elif image_film:
        sound_content.append({"type":"text","text":"产品形象片。只看可见的商品特征、主受众和简报，mode=ROOM。无需购买动机、推销或人声。给出商品独有的光影变化与真实空间声。"})
    else:
        sound_content.append({"type":"text","text":"用户需要人声。主要听众按明确要求及主图的品类与使用者判断，区分送礼人、使用者与说话人。模式："+request})
    if brand_vo:
        sound_content.append({"type":"text","text":"本片仅要求品牌旁白。以主图和真实日常场景构思，结合受众写语气。避免推销、虚构痛点、宣称功效或承诺一步搞定。"})
    if visual.get("no_indicators"):
        sound_content.append({"type":"text","text":"镜头只安排正常使用和真实的物理变化。不编指示灯、按钮、断电测试。避免暗示可以无人看管。保护功能交给旁白。"})
    if card:
        sound_content.append({"type":"text","text":"本片购买动机卡："+json.dumps(card,ensure_ascii=False)})
    messages=[{"role":"system","content":skill.read_text(encoding="utf8")},{"role":"user","content":sound_content}]
    response,_=complete(llm,messages,{**params,"temperature":.18,"max_tokens":480})
    sound_raw=reply(response)
    plan=normalize(sound_raw,brief,options)
    if visual.get("refs") and (plan["fallback"] or not plan["product"] or not plan["audience"]):
        # Retry the sound decision on the same references, independently of the H3 shot list.
        reminder={"type":"text","text":"上一份声音方案缺字段。仅返回完整紧凑的 JSON，不写分镜、解释或代码块。product、audience、treatment、concept、mode、speaker、tone、music、beat、reason、fact、need 都是字符串，分别不超过二十个字。只从已有曲库选择 music 代号。用户要求静音、纯现场或无配乐时用 NONE。"}
        retry=[messages[0],{"role":"user","content":[*sound_content,reminder]}]
        second,_=complete(llm,retry,{**params,"temperature":.10,"max_tokens":700})
        candidate=normalize(reply(second),brief,options)
        if not candidate["fallback"] and candidate["product"] and candidate["audience"]:
            plan=candidate
        elif plan["fallback"]:
            # Missing JSON is not an explicit request for silence. Let the existing selector
            # choose among cleared tracks using the finished shots. normalize still owns all opt-outs.
            plan=normalize(json.dumps({"mode":plan["mode"],"music":"FLOW"}),brief,options)
            plan["fallback"]=True
    if visual:
        plan["visual"]=visual
        if visual.get("montage"):
            plan.update(treatment="多机位产品形象片",concept=visual["change"]+" · "+visual["place"],beat=visual["camera"])
        elif visual.get("refs"):
            plan.update(treatment=visual["labels"],concept=" · ".join(visual[k] for k in ("place","action","change") if visual[k]),beat=visual["labels"]+" · "+visual["camera"])
        elif acted:
            plan["treatment"]="人物体验" if visual["cast"]=="CAST" else "手部演示"
            plan["concept"]=" · ".join(visual[k] for k in ("place","action","change") if visual[k])
            plan["beat"]=visual.get("camera") or visual.get("action") or plan["beat"]
    if visual.get("styling"):
        plan["beat"]+=" · 造型 "+visual["styling"]
    if plan["mode"] in ("ROOM","MUTE"):
        cast(plan,brief,options,{})
        concept=plan["concept"]
        plan["reason"]="产品形象片 · "+("完全静音" if plan["mode"]=="MUTE" else "用光影、镜头和现场声呈现产品，不加口播。")
        if plan["treatment"] and concept:
            plan["reason"]=plan["treatment"]+" · "+concept
        plan["tone"]=""
        plan["beat"]=plan.get("beat") or "沿可见轮廓建立辨识，切入标志性局部，回到完整商品。"
        film=("无声表演。保留场景与物件的同步拟音，不写对白，不加解说，不写 <d>，voiceover_cn 填 NONE。人物表演与环境变化是本片主体，商品作为动作的起因与视觉落点。" if acted else FILM_GUIDE)
        rule=guide(plan,duration,options)+"\n"+film+"\n本片的拍法："+plan["reason"]+"\n主图细节："+plan["fact"]
        if text_free(brief):rule+="不添加促销文字或界面。"
        return plan,rule
    if brand_vo and plan["mode"]=="VO":
        cast(plan,brief,options,{})
        plan["brand_voice"]=True
        plan["reason"]="品牌旁白 · "+plan["reason"]
        line=_copy(llm,skill.parents[1]/"copy-editor"/"SKILL.md",brief,plan,duration,params,complete,reply,product_only)
        if not line:
            raise ValueError("品牌旁白未通过事实与时长检查，请换一个种子，或在 #725 填入指定原话。")
        plan["copy"]=line
        rule=guide(plan,duration,options)+"\n品牌形象片，画面以实物和使用场景为主。"+plan["concept"]+"。不要促销界面、压字或夸张对比。配音由后期完成，画面不说话。voiceover_cn 只写核定原句："+line
        if re.search("断电|温控|过热|保护",brief):
            rule+=" 保护功能由旁白准确表达，不编触发过程、虚构指示灯、停电事故或危险测试，视觉证据来自正常使用时可见的变化。"
        return plan,rule
    pacing(plan,options,brief,shots)
    if (plan["speaker"]=="Serena" and plan["mode"]=="VO"
        and options.get("speaker") not in SPEAKERS and not options.get("tone")
        and not re.search(r"温柔|温暖|柔和|轻柔|柔软|沉稳|舒缓|耳语|文静|治愈|慢|安静|低声|小声|男声|男音|低醇|指定",brief)
        and re.search("快门|出发|转身|通勤|高峰|运动|街拍|抓拍|抬手拍|出游|旅拍|冲刺|骑行|掏出",plan["beat"]+plan["need"]+brief)):
        plan["speaker"]="Vivian"
        plan["tone"]="清晰自然，像边走边告诉身边的人，动作前略快，落点稍停，尾句收住。"
        plan["reason"]+=" 用清晰的近距离说话声衔接动作。"
    plan["manual"]=bool(options.get("manual"))
    if product_only and plan['mode']=='TALK' and options.get("mode")!="TALK":
        plan['mode']="ROOM" if re.search(r"无旁白|不要旁白|不加旁白|不用旁白",brief) else "VO"
    if duration<=8 and plan["mode"]=="VO" and not options.get("tone"):
        plan["tone"]=re.sub(r"(?:非常|极|十分)?(?:舒缓|缓慢|缓缓|慢速|慢|缓)","适中",plan["tone"])+" 短片一口气自然说完，不拖长停顿。"
    plan["qa"]=bool(plan["mode"]=="TALK" and re.search(r"一问一答|一人问.{0,9}一人答|一个问.{0,8}一个答|一人提问|一问一回",brief)
                    and not re.search(r"逐字|原话|原样|不改|不能改|照读|按这|一字不",brief))
    if card:
        plan["buyer_card"]=card
        performance(plan,options,brief,card)
    if text_free(brief) and re.search("购物车|屏幕|标签|第二件半价|价格|界面|立减|弹窗|字卡|字幕|优惠券|折扣|半价|促销|文字",plan["beat"]):
        plan["beat"]="，".join(card.get(k,"") for k in ("opening","proof","finish") if card.get(k)) or "在实景中展示主商品"
    rule=guide(plan,duration,options)
    if text_free(brief):
        rule+="\n硬要求：画面只拍实物、实景和用户要求的人物。所有促销信息只能通过声音表达，不能入画。不要购物车页面、电子界面、活动价签、屏幕、字幕或任何新文字。主图原包装保留。"

    if card:
        rule+="\n本片购买动机卡（服从简报和主图事实）："+json.dumps(card,ensure_ascii=False)
        rule+="\n按 opening、proof、finish 组织画面，不能另做一条互不相干的故事。先给人继续看的原因，随后让实物证明主张，最后给到使用结果。用户规定或白模提供的镜头调度优先，勿重复朗读画面。"
        if plan["mode"] in ("TALK","VO") and not plan["qa"] and not plan["foreign"] and not re.search(r"两人|对话|一人一|两位|双人|问答",brief):
            slogan=options.get("tagline","").strip()
            from .ad_emotion import emotional_take
            line=emotional_take(llm,brief,card,plan,duration,product_only,params,complete,reply,unsupported,visible_copy_conflict,slogan,shots)
            if line:
                if not options.get("tone") and not re.search("语气|语速|气声|耳语|低声|方言|口音|慢速|低沉|四川话",brief):
                    plan["tone"]=plan["acting"]
                rule=guide(plan,duration,options)+"\n本片唯一情节与购买理由："+json.dumps(card,ensure_ascii=False)
                rule+="\n本片必须演到最后一项可见动作，不能停在拿起商品微笑。让镜头给台词的未尽之意一个答案。首尾的物品数量和开合状态一致，不要自行动画。"
                if text_free(brief):rule+="画面只拍实景实物，禁止新增文字和价格界面。"
            else:
                line=pitch(llm,brief,card,plan,duration,product_only,params,complete,reply,unsupported,visible_copy_conflict,slogan)
            if line and slogan:
                prefix=line.split(slogan.rstrip("！!。."),1)[0].rstrip("，, ")
                line=prefix+("" if prefix.endswith(("？","?","。","！","!")) else "。")+slogan
            if line:
                if plan["mode"]=="VO":
                    plan["copy"]=line
                    rule+="\n已审定独立旁白（优先于字数建议）："+line+"\n只在voiceover_cn逐字填回。"
                else:
                    plan["spoken"]=line
                    rule+="\n人物中文台词已审定。只写一处 <d>"+line+"</d>。留出说完整句话的时间。"
            else:
                plan["editor_fallback"]=True
    if plan["qa"]:
        rule+="\n本次必须两个人接话。围绕这一件商品发生的具体使用动作提问。第一人一句真问题，句末有问号；第二人对该问题给出具体回答，回话要听得出在答什么。只用两处独立 <d> 标记。不要两个独立短口号，不要把场景道具当成商品，不要擅自复制商品。"

    if duration<=8 and plan["mode"]=="VO":
        rule+=f" 短片旁白最多{round(1.9*duration)}字，仅一个短句。用户指定的原话优先。"
    if card and not shots and not re.search(r"先拍|开头先|开头不要|悬念|最后才|后半|不露|开场先",brief):
        rule+="\n前三秒让主商品清晰可辨。人物说话时商品在胸前或手边，第一段 detailed_description 必须带 <Subject 1> 并说明它与说话人的位置关系。台词中出现的结果要趁商品在镜内时说。场景要求、参考视频机位和用户指定顺序优先。"
    if card and re.search(r"水杯|随行杯|保温杯|水壶|饮料瓶",card["product"]+brief) and not shots:
        if re.search(r"喝一口|喝水|饮用|饮水|开盖|拧开|抿一口",brief):
            rule+="\n有盖的容器必须先拍清打开并取下盖子，才能喝。喝水时保持杯口敞开，不得隔着盖子喝。"
        else:
            rule+="\n全片杯盖始终拧紧，手只握杯身，不要触碰、拧动、取下或放回杯盖。不要喝水或出现开盖声和吞咽音。每段写明盖子仍拧紧。"
    if card and "香水" in card["product"]+brief and not shots:
        if re.search("给自己|不等谁|自己买|自己选",brief) and not re.search("闻一|喷|开盖|试香|闻香|不带包|不要包",brief) and not product_only:
            rule+="\n不安排试香或嗅闻。香水瓶保持关闭且远离脸部。开场实物特写，随后人物把它放到随身包，最后是她独自赴约享受现场。要有手部细节与人物环境的景别变化，不许再次复制香水瓶。"
        elif re.search("送她|礼物|送给|送礼|送爱人|送女|送男",brief) and not re.search("试香|闻香|闻一|喷[香洒一]|试喷|开盖|打开瓶盖",brief):
            rule+="\n礼物交接时整瓶保持闭盖。只拍手部交接和听见心意的眼神变化。瓶子保持在胸口以下，不凑向鼻子，不试闻或喷香。感情的落点是看对方的反应。现场声是衣料或接触的声音，不要喷雾声。"
        else:
            rule+="\n如果要喷香水，交代开盖、露出喷头，保持同一只瓶子。喷完不要自动复原瓶盖，可以切到人物的反应或去赴约。礼物或自用要在同一个故事里落实，不能只展示瓶子或反复闻香。"
    if card and plan.get("editor_fallback"):
        plan.update(fact=card["evidence"],need=card["payoff"],beat=card["proof"])
        if card.get("angle")=="送礼心意":
            plan.update(fact=card["product"],beat="重点说收到礼物以后平日使用它的某个具体场合，不描述包装。")
        elif card.get("angle")=="风格搭配" or re.search("穿搭|御姐|职场风|搭配|商务范",brief):
            plan.update(fact=card["product"],need=card["buyer"],beat="说明从哪个场合到哪个场合都愿意用它的理由，不描述颜色、零件、气场和工艺。")
    if not card and (plan["fact"] or plan["need"]):
        rule+="\n实物依据："+plan["fact"]+"。本片购买动机："+plan["need"]+"。结合画面核实，不得增加商品没有的功能或违背人物限制。"
    if (matches and plan["mode"]=="VO" and not plan.get("copy") and not options.get("manual")
        and not re.search(r"逐字|原话|原样|不改|不能改|照读|按这|一字不",brief)):
        copy=_copy(llm,skill.parents[1]/"copy-editor"/"SKILL.md",brief,plan,duration,params,complete,reply,product_only)
        if copy:
            plan["copy"]=copy
            rule+="\n本片审定旁白（仅作朗读内容，覆盖通用字数建议）："+copy+"\n按这句话组织镜头，voiceover_cn 逐字填回，画面里不写这句话。"
    cast(plan,brief,options,card)
    if plan["mode"]=="TALK":
        rule+="\n出镜表演最终要求："+plan["tone"]+"。声线符合实际说话角色。"
    return plan,rule

def review_exchange(llm,result,plan,prompt,params,complete,reply):
    """Repair spoken lines alone if the full director rewrite still failed."""
    if plan["mode"]!="TALK" or plan.get("manual"):
        return result
    brief=prompt.partition("用户说明：")[2].partition("\nAD_SOUND_SETTINGS=")[0]
    if re.search(r"逐字|原话|原样|不改|不能改|照读|按这|一字不|口号",brief):
        return result
    lines=re.findall(r"<d>(.*?)</d>",result,re.S|re.I)
    if len(lines) not in (1,2) or (plan.get("qa") and len(lines)!=2):
        return result
    problems=copy_problems(result,plan,prompt)+dialogue_issues(result,plan)
    if not problems:
        return result
    context=re.split(r"(?im)^detailed_description\s*[:：]",result,maxsplit=1)[-1][:1500]
    job=("你负责复核人物的简短中文对白。只改对白，不改变说话人、表演、先后顺序或场面。"
         "避开所有未经用户说明的功能，即使它出现在品类名中也只用通用名。"
         "例如不能把普通杯子说成保温杯。围绕画面可见的一件具体小事说人话。"
         "每人一句，每句不超过14个字。返回 JSON 字符串数组，不加角色名或标签。")
    if plan.get("qa"):
        job+="第一句针对这件商品提问，以问号结束，第二句直接回答。"
    material=json.dumps(dict(brief=brief,scene=context,lines=lines,problems=problems),ensure_ascii=False)
    response,_=complete(llm,[{"role":"system","content":job},{"role":"user","content":material}],
                        {**params,"temperature":.2,"max_tokens":150})
    raw=reply(response)
    try:
        revised=json.JSONDecoder().raw_decode(raw[raw.index("["):])[0]
    except ValueError:
        return result
    if not isinstance(revised,list) or len(revised)!=len(lines) or not all(
        isinstance(x,str) and 1<=len(x.strip())<=18 and not re.search(r"[<>\n：:]",x) for x in revised):
        return result
    it=iter(revised)
    return re.sub(r"<d>.*?</d>",lambda m:"<d>"+next(it).strip()+"</d>",result,flags=re.I|re.S)

def _brand_edit(llm,skill,brief,plan,duration,params,complete,reply,product_only,terms):
    """Shortlist spoken ideas with no shot log in the input, then listen for credibility."""
    from .ad_pitch import _ask,_json,_field
    from .ad_refs import voice_notes
    scene=plan.get("visual") or {}
    cap=min(26,round(duration*1.7))
    audience=plan.get("audience","")
    product=plan.get("product","")
    # The art director needs the full visual description. Copy only needs a natural category name.
    categories=r"手提包|斜挎包|双肩包|单肩包|托特包|公文包|手袋|皮包|背包|耳机|手表|腕表|香水|面霜|精华液|口红|水杯|保温杯|咖啡杯|热水壶|烧水壶|电水壶|台灯|音箱|相机|运动鞋|高跟鞋|墨镜|眼镜|项链|戒指|围巾|钢笔|钱包|水壶"
    match=re.search(categories,product)
    audio=bool(re.search("耳机|耳麦|音响|音箱|headphones?|earbuds?|headset|loudspeaker",product+brief,re.I))
    fashion=bool(re.search("包袋|皮包|手袋|手提包|背包|托特包|挎包|手包|handbag|tote bag|purse",product+brief,re.I))
    category=match[0] if match else product
    # A guessed audience motive must not silently turn into a product claim.
    if audio and not terms:
        audience="听众"
        if re.search("earbuds|headphones?|headset",category,re.I):category="耳机"
    raw=dict(简报=brief,商品类别=category,受众=audience,
             上限=cap,必须保留的原词=terms,有人物=scene.get("cast")=="CAST")
    role=("为品牌短片写中文独白。只输出 JSON，三个键 a、b、c，各一句能直接朗读的不同提案。"
          "a 用第一人称说一个自己做的选择，b 说一个日常里的反差，c 写一句潜台词。让人听见说话人的态度，避免报商品名。"
          "每句9至上限字，最多一个逗号。给观众自己想明白的空间。不要念场景、动作、光线或外观，勿把拍摄要求和气质词直接当台词。"
          "避免机械升华、给颜色配量词、假装消费者评价、虚构场所和具体人物经历，不承诺效果。简报给了功能原词时必须原样出现。"
          "从使用者的角度写，通勤时尚写一个人面对日程的态度，随身听觉产品写自己想听什么、想把时间花在哪，家居写人在家如何度过一刻。不要写商品动作。不要为了说全而硬补一个结尾。")
    raw_text=json.dumps(raw,ensure_ascii=False)
    if not terms:
        role+=(" 写出商品和人之间的一点真实关系。不要把风格词同义替换后当结论。"
               "找一种只有这个品类才有的日常取舍，借产品基本用途和生活里的另一层意思做联系。不要用气场、底气、态度、定义、自由、松弛、治愈、自信、从容做答案。"
               "服饰箱包可以从取舍随身物品、自己安排轻重与先后来写。声音产品考虑生活里听什么、何时听的主动权。允许日常称呼商品。")
    if audio and not terms:
        role+=" 耳机或音箱广告写享受聆听的积极感受。想想喜欢的歌和某段路有什么关系，听者会为之主动做哪件小事。不得借安静、屏蔽外界、静音、听不见或消除噪音来暗示性能。"
    if fashion and not terms:
        role+=" 不写忙着赶路。让说话人谈自己愿意随身带什么、留下什么，或怎样决定日程中的轻重。用真实会说的具体名词，克制，不造金句。"
    cue,anchor=brand_anchor(product,brief)
    if cue and not terms:
        role+=cue
        raw_text+="\n"+cue
    def valid(line):
        if not isinstance(line,str) or not 8<=len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]",line))<=cap:return False
        if not re.search(r"[\u3400-\u9fff]",line) or re.search(r'[a-zA-Z0-9#「」【】\[\]()（）:：\n？?！!]|旁白|画外音|方案|广告词|提案',line):return False
        if len(re.findall(r"[，。；、,]",line.rstrip("。")))>1:return False
        if terms and not any(t in line for t in terms):return False
        if anchor and not terms and not re.search(anchor,line):return False
        if unsupported(line,brief) or voice_notes(line,scene,brief):return False
        if product_only and visible_copy_conflict(line,brief):return False
        if re.search("电热|烧水|断电|电器",brief+str(product)) and re.search("关火|熄火|停火|停电|守着|放心离开|无需看管|不用管|无人看管",line):return False
        return not editorial_fault(line,brief)
    proposals=_json(_ask(llm,role,raw_text,params,complete,reply,.68,260))
    if not isinstance(proposals,dict):proposals={}
    kept=[_field(proposals,k,76).strip('“”" ') for k in "abc"]
    kept=[t for t in kept if valid(t)]
    critic=("你是负责录音棚试读的中文广告文案总监。扔掉朗读动作、用颜色代称商品、虚构功能和换任何商品都适用的文案。"
            "挑一个最有记忆点的日常细节，改成一句自然且有余味的人话。听众能联想到这件产品怎样参与生活。"
            "商品名要像日常用词，省掉色号和形状。拒绝模板式励志和结尾升华，避免把用户的风格词念出来。"
            "必须保留简报的功能原词，不能暗示未说明的性能。若提案全空就重写。最多一个逗号。只返回一条朗读正文。")
    line=_ask(llm,critic,raw_text+"\n候选："+json.dumps(kept,ensure_ascii=False),params,complete,reply,.31,106).strip('“”" ')
    if valid(line):kept.append(line)
    if cue and not terms:
        # Let a new writer respond to the product category without seeing other drafts.
        spare=_ask(llm,"品牌短片收尾。只输出一句中文口语，不超过二十字，不加引号。请把品牌态度藏在日常物件与人的关系里。"+cue,brief,params,complete,reply,.45,100).strip('“”" ')
        if valid(spare):kept.append(spare)
    if kept:
        # Prefer category-specific speech and avoid ending with a generic affirmation.
        def grade(t):
            anchors=("包|装|带|留|放|要紧|轻重|取舍|随身" if re.search("包|手袋",category)
                     else "听|歌|声音|安静|耳|音量" if re.search("耳机|音箱|headphone",category,re.I)
                     else re.escape(category))
            return (3*int(bool(re.search(anchors,t)))+int("，" in t)
                    +int(bool(re.search("我|自己|喜欢|想要|愿意|只带|留给|多走",t)))+int(9<=len(t)<=20)
                    -len(re.findall("态度|自由|温柔|向往|勇气|自信|从容|品味|喜欢的自己",t)))
        return max(reversed(kept),key=grade)
    # Keep the slate clean. Don't reintroduce a full product title after the editor rejected one.
    again=_ask(llm, "写一句中文品牌独白，只输出正文。让一个人说出自己日常中的小小偏好或决定，不形容物品，不说部件、颜色、外观和品牌名，不喊口号，不复述要求。", raw_text,params,complete,reply,.53,90).strip('“”" ')
    if valid(again):return again
    # A short closing line may be stronger than a literal product story.
    minimal={"用途":brief,"品类":category,"必需原词":terms}
    for temp in (.43,.66):
        take=_ask(llm,"你是品牌广告撰稿人。为已经拍好的画面写一句点题的心里话。八至十六个字，只输出一句。用第一人称，真诚、松弛，有取舍，不念物品名称，不描述动作和场景，不照搬风格要求。保留必需原词。",json.dumps(minimal,ensure_ascii=False),params,complete,reply,temp,70).strip('“”" ')
        if valid(take):return take
    return ""

def brand_anchor(product,brief):
    if re.search(r"不(?:能|要|用)?(?:提|说|点出|出现).{0,6}(?:品名|商品|产品|名字|包字)|只讲|只谈|念白原话|原句|照读|逐字",brief):return "",""
    if re.search("耳机|耳麦|耳塞|headphones?|earbuds?|headset",product+brief,re.I) and re.search("轻松|轻快|自在|愉快|松弛|散步|开心|随性",brief):
        return ("轻松的耳机广告。请用一件喜欢听歌的人会做的日常小事说出听歌的乐趣。带上歌、曲子、播放或旋律的日常用词，"
                "不提歌名和歌词。语气愉快，有一点俏皮，像和朋友聊天，不煽情，不抒发遗憾，不渲染与世隔绝或降噪效果。","歌|音乐|曲子|旋律|播放|单曲|耳机|节拍|再听|重听|副歌")
    if re.search("包袋|皮包|手袋|手提包|背包|托特包|挎包|手包|包包|handbag|tote bag|purse",product+brief,re.I):
        return ("让人听出这是包的广告。用日常称呼‘包’或‘手袋’，自然地讲一个人出门时愿意随身带着什么。"
                "重点是说话人的选择、品位与主见。不可描述结构、容量、颜色、动作或推断包里实际装了什么。"
                "不能直接宣称有气场、底气或自信，不下人生结论。","包|手袋|随身带|带在身边")
    return "",""

def editorial_fault(line,brief):
    if re.search("轻松|轻快|自在|愉快|松弛|开心|随性|欢快",brief) and re.search("没敢|没说出|遗憾|难过|离别|伤感|孤独|寂寞|想念|思念|不敢|失去|压力|委屈|说不出|没说完|告别|悲伤|逃离|眼泪|无人|失恋",line):return True
    if re.search(r"挤掉水分|挤出水分|挤进|整段通勤|剩下的才|(^|，)气场|气场就|气场稳|手提包.{0,8}通勤|装下.{0,6}(世界|生活|梦想|底气|自信|气场|从容|无限|可能|一切)",line):return True
    if not re.search("降噪|静音功能|隔音|消音",brief) and re.search("没(?:有)?声|没了声|听不[到见]|只听得见|全都静|万籁|噪音|降噪|隔音|屏蔽|消音|静音|消失|世界.{0,4}静|海浪.{0,5}静|挡在外|外界.{0,3}远|只剩下?耳机|喧嚣.{0,4}(散|远)",line):return True
    if re.search(r"([一-龥]{3,})[，、。].{0,6}\1",line):return True
    if re.search("气场.{0,12}底气|底气.{0,12}气场|自带的|自信.{0,8}自信|定义自我|我的主场|我做主|由我定义|为自己代言|做自己的|态度就是|取悦自己",line):return True
    if any(w not in brief for w in re.findall("会议室|写字间|办公室|候车室|办公楼|写字楼|电梯口|地铁口|站台|车站|高铁|机场|咖啡厅|咖啡馆",line)):return True
    if re.search(r"气场.{0,4}(稳|足|开|场|到位)|酒红包|按时打卡|撑起|下意识|托住|整段通勤|挤进|拎正|拎起|脚步.{0,5}(稳|底气)|稳稳的|说走就走|犒劳自己",line):return True
    detail=r"梯形|圆柱形|金属锁扣|五金|提手|手柄|金色锁扣|皮面|耳罩|指尖|手指|单手|双手|锁扣|拉链|耳机贴|扣上|扣合|耳朵上|金属扣|握住|提起|捏住|推开|轻抚|轻触|戴上耳机|拿起|佩戴|耳机戴|贴上耳朵|按下开关|拧开|一抹|一缕|托住|接住|撑住|装下.{0,6}(?:日常|心情|从容|底气|优雅|自信|气场)"
    if any(w not in brief for w in re.findall(detail,line)) and not re.search("讲解|特写介绍|解说动作|描述画面|逐镜讲解",brief):return True
    if re.search(r"(?:酒红|墨绿|浅蓝|暗红|湖蓝|深蓝|灰蓝|黑色|金色|橙色|红色|白色).{0,5}(?:耳机|手提包|皮包|耳麦|手袋|台灯|瓶身)",line):return True
    if re.search(r"(?:这|那|一)(?:只|个|抹|款|点|片|枚)(?:酒红|墨绿|浅蓝|暗红|湖蓝|深蓝|灰蓝|白色|黑色|红色|金色|橙色)(?:[，。、]|在|就|让我|是|陪|给|让|带|的|才|把|$)",line):return True
    if re.search(r"气场(?:刚好|稳了|拉满|撑|全开|到位)|确认.{0,10}在不在|撑住这一天|才走得顺|自带气场|高级感|大牌感|稳稳接住|刚好接住|恰到好处|每一刻都|赶快|立即下单|轻松拿捏|松弛感|氛围感|仪式感|还在|陪你度过|喧嚣吹散|世界安静|不止是|无需多言|为你而生",line):return True
    return False
