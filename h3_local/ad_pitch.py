"""Commercial planning for the local H3 product skill. No external calls."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent/"custom_skills"/"h3-product-commercial"/"buyer-brief"
LOCK = re.compile(r"逐字|原话|原样|不改|不能改|照读|按这|一字不|别改|就要说|不许改|照着说")
FIELDS = ("product","buyer","friction","evidence","payoff","opening","proof","finish","angle")

def _json(raw):
    try:
        return json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0]
    except (ValueError,TypeError):
        return {}

def _field(data,k,n):
    x=data.get(k)
    return x.strip()[:n] if isinstance(x,str) and not re.search(r"[\n<>{}]|AD_SOUND",x) else ""

def _ask(llm,system,user,params,complete,reply,temperature,tokens):
    response,_=complete(llm,[{"role":"system","content":system},{"role":"user","content":user}],
                        {**params,"temperature":temperature,"max_tokens":tokens})
    return reply(response).strip()

def strategy(llm,brief,content,params,complete,reply,solo):
    # Isolate the merchandise. The copywriter must not receive the shot list or style clip.
    hero=next((x for x in content if isinstance(x,dict) and x.get("type")=="image_url"),None)
    if not hero:
        return {}
    s="主商品见图。"+("只拍商品，无演员，无手。" if solo else "镜头和演员由分镜阶段另行决定。")
    s+="\n用户简报："+brief
    raw=_ask(llm,(ROOT/"SKILL.md").read_text("utf8"),[hero,{"type":"text","text":s}],params,complete,reply,.35,510)
    data=_json(raw)
    card={k:_field(data,k,64) for k in FIELDS}
    if not all(card[k] for k in ("product","evidence","payoff","friction")):return {}
    verify=("你是苛刻的品牌事实编辑。用主图和用户原话检查创意，不向受众展示这个过程。"
            "所提承诺能仅由图或简报证明吗？用户对文案态度的要求不是性能或感官事实。视觉造型不能推出拍摄品质、携带重量、气味、口味、触感、功能参数等。"
            "删掉虚构规格、比较优势、对竞品的贬低以及对收礼人反应的断言。不要把画面摆件说成赠品。"
            "若理由站不住脚，改用实际使用情景中能想象的一步。送礼突出礼物被反复用到的意义，别推断她喜欢何种味道。"
            "购买动机必须能回答买了以后具体哪件事不同了。镜头要能拍到支持那个理由的依据。"
            "纯商品时不得让实物自己开合或凭空位移。只拍已有布局。促销条件要用声音讲清，镜头拍商品，不能想象订单界面、弹窗、购物车屏幕。不得添加违背用户要求的人物或文字。保持用户原意。"
            "把修正后的完整卡片按原键名返回 JSON，全部为简短字符串，每项最多26个字。不写解释。")
    checked=_json(_ask(llm,verify,[hero,{"type":"text","text":s+"\n待审："+json.dumps(card,ensure_ascii=False)}],params,complete,reply,.16,510))
    values={k:_field(checked,k,64) for k in FIELDS}
    card=values if all(values[k] for k in FIELDS[:5]) else card
    if not re.search(r"竞品|对比|比较|替代|比起|换掉",brief):
        for key in ("friction","payoff","opening","proof","finish"):
            if re.search("廉价|掉价|拿不出手|寒酸|太土|没档次|单反|别再用|比.{1,10}(?:更|好|轻|快|强|省)|碾压|完胜",card[key]):
                card[key]=""
    for key in ("evidence","proof","payoff","finish"):
        card[key]=re.sub(r"镜头伸出后|自动伸出|镜头伸出[，、]?|拍出清晰照片|轻若无物","",card[key]) if "镜头伸" not in brief else card[key]
    if card["angle"]=="送礼心意" or re.search("礼物|送礼|赠礼|纪念日",brief):
        card["angle"]="送礼心意"
        card["friction"]="挑一件对方在特别的日子之后也有机会用的礼物"
        card["payoff"]="让礼物在下一次约会或日常相处时还能派上用场" if re.search("女友|女朋友|男朋友|男友|爱人|伴侣",brief) else "挑一件在平日里用得上的礼物"
    if "第二件半价" in brief and not re.search("不提|别提|不说|不读|不要念",brief):
        card.update(angle="优惠决策",friction="购买一件还是两件更合适",payoff="按真实需要考虑第二件，只有第二件半价")
    if not card["friction"]:
        card["friction"]="这件商品和使用者的生活习惯、日常搭配是否合适"
    if not card["payoff"]:
        card["payoff"]=card["finish"] or card["proof"] or card["evidence"]
    if solo:
        # An actorless packshot cannot zip itself up, pour or switch itself on.
        for key in ("opening","proof","finish"):
            if re.search(r"手|有人|拉上|拉开|拉链合|合上|合拢|扣上|拧开|开盖|打开|取出|收起|拿起|塞进|装入|喝|倒入|喷洒|喷出|按下|伸出|放进|递给|亮起|自动",card[key]):
                card[key]={"opening":"从能看出用途的局部切入，保持图中状态",
                           "proof":"移动焦点让人看清已有设计。"+card["evidence"],
                           "finish":"拉回完整实物，维持主图状态，留出看清产品的时间"}[key]
    return card

def _issues(line,brief,solo,lo,hi,unsupported,conflict):
    if not isinstance(line,str) or not line.strip() or re.search(r"[<>{}\[\]\n#：]|AD_SOUND",line):
        return ["只写可直接朗读的一段中文"]
    reasons=[]
    n=len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]",line))
    if n<lo or n>hi:reasons.append(f"现有{n}字，"+("太长，缩到"+str(round(hi*.72))+"字" if n>hi else "至少"+str(lo)+"字"))
    claims=unsupported(line,brief)
    if claims:reasons.append("删除未经说明的功能或承诺，改用普通品类名，不能说"+"、".join(claims))
    if solo and conflict(line,brief):reasons.append("未拍摄的人物动作")
    if not re.search(r"[\u3400-\u9fff]",line):reasons.append("要求中文")
    if any(x not in brief for x in re.findall(r"(?<![A-Za-z])[A-Z]{2,}(?![A-Za-z])",line)):reasons.append("不要念没有指定的英文标签")
    if any(x not in brief for x in re.findall(r"廉价|掉价|拿不出手|寒酸|很丑|丢人|太土|没档次|掉档次|比别人|虚头巴脑|你就赢了|稳赢|不腻|不刺鼻|不呛|随手出片|更出片|张张出片|更上镜|更显瘦|更耐用|不用修图|别修图|理直了|拍出.{0,4}清晰|装得下所有|光影|流转|折射|光线|扫过|映照|刚好接住|恰到好处|接住|每一刻|每一份|仪式感|高级感|静谧|松弛感|触手可及|井然有序|轻松拿捏|闭眼入|宝子们|谁懂|告别烦恼|不止是|从此告别|治愈|完美解决|一秒搞定|手慢无|限时抢购|再也不|百分百|不再有|永远不会|绝不|无论何时",line)):
        reasons.append("删画面词、绝对化承诺和通用套话")
    if (re.search(r"别带|别买|别用|别选|别整|别修|还在用|单反|比.{1,10}(?:更|轻|快|强|省)",line)
        and not re.search("对比|比较|替代|别带|别用|别买|单反",brief)):
        reasons.append("别贬低其他选择或编竞品比较，讲这款商品，听者应立刻明白你推荐哪一件")
    if not re.search("外观讲解|介绍颜色|逐个介绍|介绍外形",brief):
        head=re.split(r"[？，。！、；]",line,1)[0]
        if len(re.findall(r"哑光|琥珀色|[金银红黑蓝黄白橙绿][色盖边环]|墨绿|杯身|罐身|瓶身|瓶盖|机身|金属|玻璃|方形|圆柱|纹理|质感",head))>=2:
            reasons.append("开头是外观清单，换成选择场合或听众关心的事")
    if any(term not in brief for term in re.findall(r"这杯(?:哑光|金|墨绿|[深浅].色)|颈环|哑光金|不抢戏|撑气场|气场全开|有格调|不掉价|明天穿|竖向绑带|你值得拥有|收获满满",line)):
        reasons.append("改成口语里常用的完整商品名，别念工艺词、方位或零件")
    if solo and not re.search(r"操作|教程|演示|说明书|逐个介绍|外观讲解",brief):
        if any(x not in brief for x in re.findall(r"(?:左|右|上|下)(?:侧|方|边|面).{0,6}(?:带|袋|拉链|扣|开关|按钮|按键)|竖向|横向|拉开拉链|抽出|直接抽|按下开关|轻轻一按|拧开瓶盖",line)):
            reasons.append("只拍静物，不朗读位置和操作。讲买家在什么时刻省了哪一步")
    for term in re.findall(r"双十一|双十二|双11|双12|618|第二件半价|买一送一|满\d+减\d+|\d+元|\d+(?:\.\d+)?折",brief):
        if term not in line and not re.search(r"不提|别提|不说|不读|不要念",brief):
            reasons.append("还原原有促销条件")
    return reasons

def pitch(llm,brief,card,plan,duration,solo,params,complete,reply,unsupported,conflict,slogan=""):
    talk=plan["mode"]=="TALK"
    hi=max(6,int(duration*(1.48 if talk else 1.9 if duration<=8 else 2.55)))
    if slogan:
        hi=max(6,hi-len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]",slogan)))
        brief=brief.replace(slogan,"").rstrip("！!：:，。 ")
    lo=max(4,int(hi*(.36 if slogan else .3)))
    material={k:card[k] for k in FIELDS[:5]}
    style=card["angle"]=="风格搭配" or bool(re.search(r"穿搭|御姐|职场风|搭配|商务范",brief))
    gift=card["angle"]=="送礼心意" or bool(re.search("送给|送礼|送她|送他|送爸|送妈|礼物|赠礼|纪念日|伴手礼",brief))
    if gift:
        # Appearance stays with the cinematographer. The writer gets only the buyer and everyday use.
        product=re.sub("琥珀色?|极简|高端|哑光|方形|黑盖|金边|透明|玻璃|瓶装|方瓶|[黑红黄绿橙蓝银金]色","",card["product"])
        product=re.sub(r"[A-Za-z]{2,}","",product).strip() if re.search(r"[\u3400-\u9fff]",product) else product
        material={"品类":product,"听众":card["buyer"],"重点":"推荐一件生活中会想用到的东西，说清推荐的物件和使用时机。考虑品类用途，不编造感受。"}
    elif style:
        # Only the visual unit gets the full list of surface treatments.
        common=card["product"]
        for claim in unsupported(common,brief):common=common.replace(claim,"")
        if "水杯" in brief and "杯" in card["product"]:common="水杯"
        material={"品类":common,"顾客":card["buyer"],"选择理由":"在工作和生活中经常拿来用、与日常装扮合拍，不必费心另配"}
        material["重点"]="告诉她这个东西能陪她从什么场合到什么场合，为什么值得天天带着。不要规定她穿什么，不说穿搭气场，不从外形推性能，不念视觉细节，不用部件代称商品。"
    elif solo and card["angle"]=="实用省事":
        # Keep the factual benefit but leave the demonstration to the shot plan.
        material={"品类":card["product"],"顾客":card["buyer"],"小麻烦":card["friction"],
                  "能带来的好处":card["payoff"],"依据":card["evidence"],
                  "写法":"想象一位赶时间的人。怎么一句话让他想把这个东西带上？说人在何时能省掉哪件麻烦。方位、所有配件、数量都留给画面，不读使用说明。"}
    task=json.dumps(material,ensure_ascii=False)+"\n简报："+brief
    task+=f"\n短口播。目标约{round(hi*.72)}个汉字，最多{hi}字，宁短勿长。不要写长句。"
    task+=("人物当面开口，只用一句，两小分句以内。" if talk else "独立画外音，一到两句话。")
    if talk and re.search(r"出发|毕业|旅行|出游|旅拍|出行",brief):
        task+="两个人正商量怎么过这一天。给同伴一个想让对方参与的具体提议，把商品说清，不能只喊带上它。别念技术名词，不比较拍摄效果，不做测试结论。"
    if gift:
        task+="送礼文案，推荐给正要挑礼物的人。顺序清楚，先给出推荐，说明选什么商品，再让人想象下一次使用它的具体时刻。只设想一个场合，不预测对方反应。不讲外观，不编节气或其他纪念日，不评价别的礼物，不复述制作要求。"
    if slogan:
        task+="结尾口号另有原句。只写口号前的推荐理由，给听者一个能在日常生活中用上它的具体时刻，不写口号。"
    if card["angle"]=="优惠决策":
        task+="活动名和优惠条件照简报只念一遍。不要换算、重复或追加折扣。商品按实际需求推荐，不假设原价。若确实是第二件优惠，可以想想谁会用到第二件，给两个不同的用途或去处。"
    if solo:task+="只拍商品，不描写手部或人物的现场动作。"
    if duration<=8:task+="短片一句话，一个落点。"
    raw=_ask(llm,(ROOT/"lines.md").read_text("utf8"),task,params,complete,reply,.65,255)
    data=_json(raw)
    choices=[_field(data,k,136) for k in ("a","b")]
    def issues(s):
        errors=_issues(s,brief,solo,lo,hi,unsupported,conflict)
        if style and not gift and not re.search("外观讲解|介绍颜色|逐个介绍|介绍外形",brief):
            if any(w not in brief for w in re.findall(r"气场|线条|颈环|金环|哑光|深绿|墨绿|不抢戏|有范|显贵|高级感|不突兀|不违和",s)):
                errors.append("去掉外观、气场和旁人评价。说一件为什么愿意随身带它的小事")
            if common and 2<=len(common)<=4 and common not in s and not re.search("[A-Za-z0-9]",common):
                errors.append("明确日常商品名："+common)
        if gift and any(x not in brief for x in re.findall("她会|他会|她一定|他一定|留个念想|永远记得|一定会|肯定喜欢",s)):
            errors.append("不要预测对方反应，改成邀请、建议或设想的场合")
        if gift and any(k not in brief for k in re.findall(r"瓶身|琥珀|瓶盖|标签|方瓶|高级感|质感|不占地方|低调|包装精美|体面|气场|极简|有品位|颜色|赢了|不会错|送花|首饰",s)):
            errors.append("删除对包装、其他礼物、品位、颜色的评价，改用两人日后的具体场合")
        if gift and re.search("换季|圣诞|七夕|情人节|纪念日|春节|跨年|夏天|冬天",s) and any(x not in brief for x in re.findall("换季|圣诞|七夕|情人节|纪念日|春节|跨年|夏天|冬天",s)):
            errors.append("场合必须与简报匹配")
        if gift and 2<=len(product)<=4 and product not in s and not re.search("[A-Za-z0-9]",product):
            errors.append("明确说出品类："+product)
        if re.search(r"你就赢了|虚头巴脑|怕.{0,10}肉麻|太肉麻|掉价|廉价",s):errors.append("不能复述制作要求和贬低别人")
        return errors
    options=[{"稿":s,"须改":issues(s)} for s in choices if s]
    editor=("你是电商广告试读编辑，站在买家的位置判断哪版更值得听。"
            "把那一版改到像对一个朋友说话。先问自己听完凭什么选它，若只能答外观、光线、情绪或一句空口号，重写。"
            "一句具体的购买难题或想做的事，接这件商品如何派上用场。别先报产品名和颜色。"
            "不要写分镜，不背功能清单，不以空泛祝愿或四字成语收尾。不做没有证据的承诺，不编亲测、因果、气味、材质、促销或他人反应。"
            "不擅自许诺全都、永远、再也不会。不要使用刚好、接住、治愈、每一刻、光影、宝子、仪式感、井然有序等套话。"
            "不替人编反应，不用命令或贬低来制造欲望。别用赢了、拿捏、别整、绝了、每次、瞬间之类的万能评价。"
            "把专业名词改成顾客给朋友介绍时自然会用的词，不要念零件名称和方位。把通用夸奖换成一件能马上想象的小事。礼物侧重对方以后使用的时刻，别只说拆礼物。"
            "用户指定收尾语逐字保留。仅返回最后一段朗读正文，不写解释，不加标签。")
    ask=task+"\n候选："+json.dumps(options,ensure_ascii=False)
    def read_aloud(s):
        # A listener review without visual cues catches awkward compressed noun phrases.
        if gift or slogan or style or (solo and card["angle"]=="实用省事"):
            editor2=("你是中文广告录音棚的试读员。闭眼听这句推荐，检查量词、主语和宾语是否自然、一口气能否明白选它的理由。"
                     "把连在一起的形容词、部件或生硬名词换回正常人会说的商品名。"
                     "听起来像好友给个具体建议，别教人做事，不臆测穿着。核对代词指谁、动机与时间顺序。别把已经送出、准备送和下次使用写乱，也别承诺对方会如何反应。不要罗列包装、颜色或标记，不贬低别的产品。"
                     "已通顺且有明确用处就原样保留。有问题才改写，不加任何新事实或口号。只输出一句能读出来的正文。")
            polished=_ask(llm,editor2,task+"\n试读文本："+s,params,complete,reply,.15,120).strip('“”"「」 ')
            if not issues(polished):return polished
        return s
    for attempt in range(3):
        line=_ask(llm,editor,ask,params,complete,reply,.23,140).strip('“”"「」 ')
        problems=issues(line)
        if not problems:return read_aloud(line)
        if attempt==1:
            for other in choices:
                if not issues(other):return read_aloud(other)
        ask=task+"\n前稿："+line+"。重写解决："+"、".join(problems)+"。仅返回新短句，禁止解释和JSON。"
        if attempt==2:
            # Reset context so a bad claim from either draft cannot keep propagating.
            clean=("只根据此简报写一句中文口头推荐。收件人正要出门，像熟人说一句为什么会想用这件东西。"
                   "不要臆造性能或描述外观，不出现颜色、风格术语或部件。只输出正文。")
            hint={"日常名称":common if style and not gift else material.get("品类",card["product"]),"需求":brief,
                  "字数范围":[lo,hi],"场合":card["buyer"],"方式":"当面推荐" if talk else "旁白"}
            if slogan:hint["注意"]="另有口号，这句只说选择理由"
            fixed=_ask(llm,clean,json.dumps(hint,ensure_ascii=False),params,complete,reply,.38,110).strip('“”"「」 ')
            if not issues(fixed):return read_aloud(fixed)
            plan["review_notes"]="，".join(issues(fixed))
    return ""

def performance(plan,options,brief,card):
    """Respect user routing. Fit an existing public-domain excerpt to the job."""
    angle=card.get("angle","")
    if not angle:return
    if (plan["music"] in ("SATIE","MOZART") and options.get("music") in (None,"AUTO")
        and not re.search("钢琴|萨蒂|童|亲子|孩子|儿歌|安静|舒缓|慢|柔和|静谧|指定曲",brief)):
        tune={"实用省事":"BACH","优惠决策":"CELLO","出行分享":"CELLO","送礼心意":"SATIE"}
        if angle in tune:plan["music"]=tune[angle]
    if (plan["mode"]=="TALK" and options.get("music") in (None,"AUTO") and plan["music"] in ("BACH","SATIE")
        and re.search("旅拍|旅行|出游|出发|骑行|运动|徒步",brief+card.get("buyer",""))
        and not re.search("钢琴|巴赫|舒缓|静谧|暖调|怀旧|回忆|安静|萨蒂|慢|指定曲",brief)):
        plan["music"]="CELLO"
        plan["reason"]+=" 出行口播留给人声明亮音区，以低弦衔接现场动作。"
    if (plan["mode"]=="VO" and angle=="风格搭配" and plan["music"] in ("SATIE","BACH") and options.get("music") in (None,"AUTO")
        and re.search("御姐|利落|干练|力量|气场",brief) and not re.search("钢琴|巴赫|萨蒂|安静|温柔|舒缓|慢",brief)):
        plan["music"]="CELLO"
    if plan['mode']!="VO":return
    if not options.get("tone") and not re.search("语速|语气|耳语|低声|方言|口音|四川|温柔|缓慢|低沉",brief):
        styles={
          "实用省事":"像在给身边一个正要做决定的朋友支个招，起句干脆，说到省事的地方放慢一点。普通音量，不拖尾。",
          "送礼心意":"像私下替朋友拿主意，开头略有商量，后半句带一点笃定的笑意。自然说话，不耳语。",
          "优惠决策":"像在柜台帮顾客算清楚，条件和数字清楚，价格后略停，尾句给建议，不喊卖。",
          "出行分享":"对同行的人分享一个好主意，前半句轻快，最想留住的那件事放慢说。",
          "风格搭配":"像给熟悉的朋友提个小建议，自然语速，清晰连贯，句中不刻意换气，尾句说得有把握。"}
        if angle in styles:plan["tone"]=styles[angle]
