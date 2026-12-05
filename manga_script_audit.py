"""Targeted continuity auditing for the new manga workflow only."""
import json
import re


def _json_object(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        start = text.find('{')
        if start < 0:
            raise ValueError('出图前核对未返回有效检查结果，请重试。')
        value, _ = json.JSONDecoder().raw_decode(text[start:])
        return value


def bind_panel_cast(script, context):
    """Keep exact cast-to-action bindings visible to the image text encoder."""
    hit = re.search(r'\{\s*"page"\s*:', context)
    if not hit:
        raise ValueError('出图前核对缺少结构化当前页分镜。')
    story, _ = json.JSONDecoder().raw_decode(context[hit.start():])
    panels = story['page']['panels']
    cast = {c['id']: c for c in story.get('locked_characters', [])}
    # The existing single-page director legitimately emits 分镜/镜头 as well
    # as 第N格; titles are format, not extra narrative regions.
    numeral = r'(?:\d+|[零〇一二两三四五六七八九十百]+)'
    pattern = rf'(?mi)^[ \t]*(?:#{{1,6}}[ \t]*)?(?:\*\*)?(?:[【\[](?:画面内容|分镜描述|镜头描述)[】\]][ \t]*)?[【\[]?(?:第[ \t]*({numeral})[ \t]*(?:格|区域|区|镜)|(?:分格|分镜|镜头)[ \t]*({numeral})|(?:panel|frame)[ \t]+(\d+))[^\n]*(?:\n|$)'
    def ordinal(heading):
        token = next(g for g in heading.groups() if g)
        if token.isdecimal():
            return int(token)
        digits = {'零':0,'〇':0,'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
        if token in digits:
            return digits[token]
        if token == '一百':
            return 100
        if token.count('十') == 1:
            tens, ones = token.split('十')
            if (not tens or tens in digits) and (not ones or ones in digits):
                return digits.get(tens,1)*10 + digits.get(ones,0)
        raise ValueError('无法识别分格序号：' + token)
    headings = list(re.finditer(pattern, script))
    marked = [h for h in headings if re.match(r'^[ \t]*(?:#|\*\*)', h.group(0))]
    if len(marked) >= len(panels):
        headings = marked
    # Some directors list layout coordinates first, then actual scene headings.
    if len(headings) > len(panels):
        headings = headings[-len(panels):]
    if len(panels) == 1 and not headings:
        script = '**第1格**\n' + script
        headings = list(re.finditer(pattern, script))
    if [ordinal(h) for h in headings] != list(range(1, len(panels)+1)):
        raise ValueError(f'绘制稿分格标题不完整：应为1至{len(panels)}格，识别为{[ordinal(h) for h in headings]}；已保存分镜保留，请重试核对。')
    chunks = [script[:headings[0].start()]]
    for i, heading in enumerate(headings):
        end = headings[i+1].start() if i+1 < len(headings) else len(script)
        body = script[heading.end():end]
        identities = []
        for cid in dict.fromkeys(panels[i].get('characters', [])):
            if cid not in cast:
                raise ValueError('分格引用了未锁定的角色，请重新检查角色表。')
            character = cast[cid]
            appearance = re.sub(r'全身视图[^。]*。?|右侧仅一张[^。]*。?', '', character.get('appearance', '')).strip()
            identity = character['name'] + '（' + appearance.rstrip('。') + '）'
            name = re.escape(character['name']) + r'(?:\s*[（(]' + re.escape(cid) + r'[）)])?'
            body, count = re.subn(name, lambda m: identity, body, count=1)
            if not count:
                identities.append(identity)
        count = len(set(panels[i].get('characters', [])))
        guard = (f'本格具名主角恰好{count}人，各自只出现一次，不把两个人画成同一外貌；仅源分镜明确要求的分身、镜面倒影或同格连续时刻可例外。' if count else '本格没有指定主角，不补画其他格的角色。')
        guard += '身份说明只约束源分镜实际可见部位，手部、背影、道具特写不因此增加脸或全身；原分镜明确的背景无名人物可保留。色彩服从本页画风与黑白/强调色规则。'
        if identities:
            guard += '本格身份：' + '；'.join(identities)
        chunks.append(heading.group(0) + guard + '\n' + body)
    return ''.join(chunks)


def validate_audit(value, panel_count):
    if not isinstance(value, dict) or not isinstance(value.get('patches'), list) or not isinstance(value.get('panel_states'), list):
        raise ValueError('必须包含panel_states和patches两个数组')
    def panel_number(record):
        if not isinstance(record, dict):
            raise ValueError('每条分格记录必须是对象')
        number = record.get('panel')
        if isinstance(number, str) and re.fullmatch(r'[0-9]+', number.strip()):
            number = int(number.strip())
        if type(number) is not int or not 1 <= number <= panel_count:
            raise ValueError(f'panel必须是1至{panel_count}的单个整数，收到{number!r}')
        record['panel'] = number
        return number
    seen = []
    for state in value['panel_states']:
        seen.append(panel_number(state))
        if not isinstance(state.get('held_objects_and_states'), str) or not state['held_objects_and_states'].strip():
            raise ValueError('每格held_objects_and_states必须是非空文字')
    if sorted(seen) != list(range(1, panel_count + 1)):
        raise ValueError('panel_states必须恰好覆盖每格一次')
    for patch in value['patches']:
        panel_number(patch)
        if not isinstance(patch.get('required_change'), str) or not patch['required_change'].strip():
            raise ValueError('required_change必须是非空文字')
    updates = value.get('object_state_updates')
    if not isinstance(updates, dict) or len(updates) > 80:
        raise ValueError('object_state_updates必须是物件名称到当前状态文字的对象，最多80项')
    for name, state in updates.items():
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120 or not isinstance(state, str) or not 1 <= len(state.strip()) <= 1500:
            raise ValueError('物件状态必须包含非空名称和状态文字')
    return value


def audit_script(llm, source, instructions, params, complete, reply):
    ticket, end = json.JSONDecoder().raw_decode(source.lstrip())
    tail = source.lstrip()[end:]
    parts = re.split(r'---待核对的原始绘制稿[^\n]*---\s*', tail, maxsplit=1)
    if len(parts) != 2 or not parts[1].strip():
        raise ValueError('出图前核对缺少原始绘制稿。')
    draft = parts[1].strip()
    context = ticket.get('prompt', '')
    if not context:
        raise ValueError('出图前核对缺少原始分镜。')
    system = instructions + "\n当前阶段：找遗漏。只返回JSON，不返回绘制稿。先逐格追踪物品，再列出必须修正的问题。禁止只检查两段文字有没有抄一致；两段同时省略的持有物也需要按前格状态补齐。"
    request = {'source_storyboard': context, 'draft_to_check': draft,
        'output_schema': {'object_state_updates': {'物件名称': '本页结束时的持续状态；本页发生变化时写清第几格从何状态变到何状态'}, 'panel_states': [{'panel': 1, 'held_objects_and_states': '本格入镜人物继续持有的物品及已发生的状态'}],
                          'patches': [{'panel': 1, 'problem': '绘制稿哪里缺失或错误', 'required_change': '明确写出应画的主体、动作、持有物、状态'}]},
        'required_checks': ['逐格持有物持续，不因后格未重写而消失', '衣物与执行者', '修复/加固/覆盖等已发生状态', '格数布局与指定文字'],
        'rule': 'panel_states必须覆盖每格。patches只列实际错误，没有错误才空数组。source_storyboard中的原文与已保存分格为事实依据；draft_to_check和你推断的状态都可能有错。不得仅凭动作常识擅自增加解开、拆除、换装、放下、搬走等状态变化。例如抬起箱子不表示箱体加固绳被解开；移除固定在车上的绑带也不等于移除箱体本身的加固绳。没有源文依据的变化应删除，不为绘制稿反向编造理由。只修已有事实，不创造新物件。'}
    hit = re.search(r'\{\s*"page"\s*:', context)
    if not hit:
        raise ValueError('出图前核对缺少结构化当前页分镜。')
    story, _ = json.JSONDecoder().raw_decode(context[hit.start():])
    prior_states = story.get('carried_object_states', {}).get('objects', {})
    request['persistent_state_rule'] = '先读取carried_object_states中已经发生并持续的状态，再按当前页原始分镜逐格更新。没有发生变化的旧状态必须保留，即使本页没有提及或物品暂时离开镜头。object_state_updates只登记本页明确变化的状态、或尚未登记但前文已经明确的状态；无更新返回{}。名称优先采用locked_world_assets固定名称，不得给同一物品改名重复登记。打开/合上、系绳/解绳、装入/取出、修好/损坏、交付/收纳都必须追踪。将本页可见物品的有效状态直接写入对应格画面内容，缺失时必须列入patches；仅在摘要写状态不够。不得根据原文后续章节预知未来状态，之前图像中已经漏画也不表示故事状态已改变。'
    request['visibility_rule'] = '状态存在不等于镜头可见。必须区分内部、外部、底面和侧面：封闭箱内的书、棉布、底部补片不能变成外壳上的装饰或透视展示；原分镜没有打开或翻转物品，就不强迫显示内部/底面部件。不可见部分未画出不是遗漏，不因此增加特写、小窗或分格。仅在已有分格里补充确实可见的状态。状态记录及其解释不作为额外画面段落输出；最终稿仍严格只有原始分格。当前page_extra明确澄清内外位置时，同时纠正历史状态中的含糊或错误表述，不机械继承错误。'
    panel_count = len(story['page']['panels'])
    request['panel_count'] = panel_count
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)}]
    for attempt in range(2):
        response, _ = complete(llm, messages, {**params, 'temperature': .15 if not attempt else 0.0, 'max_tokens': min(int(params['max_tokens']), 4096)})
        raw_audit = reply(response)
        try:
            audit = validate_audit(_json_object(raw_audit), panel_count)
            break
        except (ValueError, TypeError) as exc:
            if attempt:
                raise ValueError('出图前核对格式自动修正后仍无效：' + str(exc)) from exc
            print('[漫画核对] 正在自动修正返回格式：' + str(exc))
            messages += [{'role': 'assistant', 'content': raw_audit}, {'role': 'user', 'content': f'格式校验失败：{exc}。请保持原始事实重新返回完整JSON。panel必须为1至{panel_count}的单个整数，不能是全局、0、范围或列表。涉及多格的修正分开逐格列出。panel_states每格恰好一条，held_objects_and_states为非空文字；patches每条必须含panel和非空required_change，不需要修改则为空数组。object_state_updates必须是物件名称到当前状态文字的对象，无更新返回空对象{{}}。不要添加新的剧情。'}]
    audit['object_states'] = {**prior_states, **audit['object_state_updates']}
    if not audit['patches']:
        return bind_panel_cast(draft, context), json.dumps(audit, ensure_ascii=False)
    revision = '当前阶段：按原始分镜修订。source_storyboard包含原文、已保存分格和锁定设定，是事实依据；original_draft、corrections及tracked_states可能有推断错误，冲突时必须服从source_storyboard。只返回完整修订后的绘制稿，不返回JSON或说明。落实确有源文依据的修正，在对应格画面内容中写明动作和持有物；不得为了动作方便擅自添加解开、拆除、换装、移走等新事件。原文未解除的绳结、包装和持有状态继续保留。封闭物内部或本格不可见的部件仅作为记忆，不能画到外部；不为了显示状态增加独立特写、重复人物或分格，不另起状态展示段落。保留其他正确内容、原布局、画风、对白和明确分格标题。'
    response, _ = complete(llm, [{'role': 'system', 'content': instructions + '\n' + revision}, {'role': 'user', 'content': json.dumps({'source_storyboard': context, 'original_draft': draft, 'corrections': audit['patches'], 'tracked_states': audit['panel_states'], 'persistent_object_states': audit['object_states']}, ensure_ascii=False)}], {**params, 'temperature': .15})
    result = reply(response).strip()
    if not result or result.startswith('{'):
        raise ValueError('出图前修订未返回完整绘制稿，请重试。')
    return bind_panel_cast(result, context), json.dumps(audit, ensure_ascii=False)
