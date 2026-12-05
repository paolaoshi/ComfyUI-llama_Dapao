"""Stable recurring prop/location designs, using the shared manga LLM runtime."""
import json


def ensure_visual_bible(db,ask,llm,data,split_source):
    if data.get('visual_bible_complete'):return
    chunks=split_source(data['source'],4000,False)
    assets=data.setdefault('visual_bible',[])
    for index in range(data.get('visual_bible_chunks_done',0),len(chunks)):
        if db.is_paused(data['id']):return
        text=chunks[index];lower=text.lower()
        relevant=[a for a in assets if any(word.lower() in lower for word in [a['name'],*a.get('aliases',[])] if word)]
        known=(relevant+assets[-6:])[:16]
        result=ask(llm,'VISUAL_BIBLE',{'source':text,'known_assets':known,'known_asset_names':[a['name'] for a in assets],
            'reference_facts':data.get('reference_facts',''),'instruction':'仅整理跨页反复使用的关键道具与地点设计，不收录人物、普通背景杂物、天气或临时动作。已有名字和设计沿用；给出中文名与中英文常见别名以匹配后续分格。'},data['seed']+510000+index,4500)
        proposed=result.get('assets',[])
        if not isinstance(proposed,list):raise ValueError('道具场景设定格式不完整，已完成记录保留，请继续。')
        names={a['name'] for a in assets}
        for item in proposed:
            if not isinstance(item,dict):raise ValueError('道具场景设定格式错误。')
            name=str(item.get('name','')).strip();appearance=str(item.get('appearance','')).strip();kind=item.get('kind')
            if not name or not appearance or kind not in ('道具','场景'):raise ValueError('道具场景需要名称、类型和固定外观。')
            if name in names:continue
            aliases=item.get('aliases',[])
            if not isinstance(aliases,list):raise ValueError('道具别名应为列表。')
            assets.append({'name':name[:80],'kind':kind,'appearance':appearance[:800],
                'aliases':list(dict.fromkeys([name,*[str(v).strip()[:80] for v in aliases if str(v).strip()]]))[:16]})
            names.add(name)
        data['visual_bible_chunks_done']=index+1;db.write(data['id'],data)
    data['visual_bible_complete']=True;db.write(data['id'],data)
