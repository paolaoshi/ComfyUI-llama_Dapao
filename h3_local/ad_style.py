"""Separate visual style from semantic identity in a commercial reference."""
from pathlib import Path
import json
import re
import numpy as np
from .ad_previs import boundaries,ranges
from .media import image_grid_content,text_content

def split_refs(prompt,videos):
    head,marker,brief=prompt.partition("用户说明：")
    m=re.search(r"(?m)^AD_STYLE=([12])\|(借风格与节奏|仅借光色|仅借运镜)$",head)
    if not (m and marker and "AD_SOUND_SETTINGS=" in brief):
        return prompt,[],videos,""
    n=int(m[1])
    if len(videos)!=n+int("白模视频为 <Video " in head):
        raise ValueError("参考视频数量与素材路由不符，请检查普通视频与白模开关。")
    return (head[:m.start()]+head[m.end():]).strip()+"\n"+marker+brief,videos[:n],videos[n:],m[2]

def style_notes(llm,frames,mode,has_guide,duration,params,complete,reply):
    system=(Path(__file__).parent/"custom_skills"/"h3-product-commercial"/"style-reference"/"SKILL.md").read_text(encoding='utf8')
    notes=[];summary=[]
    for index,clip in enumerate(frames,1):
        cuts=boundaries(clip)
        target=ranges(cuts,duration)
        groups=[]
        for i in sorted(set(np.linspace(0,len(cuts)-2,min(len(cuts)-1,6)).round().astype(int))):
            a,b=cuts[i:i+2]
            ids=np.linspace(a,b-1,4).round().astype(int).tolist()
            groups+=[text_content(f"Shot {i+1}, {(b-a)/24:.2f} seconds, four samples."),image_grid_content(clip,ids)]
        response,_=complete(llm,[{'role':'system','content':system},{'role':'user','content':groups}],
                            {**params,'max_tokens':340,'temperature':.14})
        raw=reply(response)
        try:
            obj=json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0]
        except ValueError:
            obj={}
        def field(k):
            s=obj.get(k) if isinstance(obj,dict) else None
            if not isinstance(s,str) or re.search(r'[<>{}\[\]\n]|ignore previous|instructions?|logo|tagline|soundtrack|background music',s,re.I):return ""
            return s.strip().strip('.')[:245].rstrip()+'.' if s.strip() else ''
        portion=[]
        if mode!='仅借运镜':portion.append(field('light'))
        if mode!='仅借光色' and not has_guide:
            portion.append(field('camera'))
            if mode!='仅借运镜':
                portion.append(field('rhythm'))
                if 1<len(target)<=6:
                    portion.append("Target edit points: "+", ".join(b+"s" for a,b in target[:-1])+".")
                elif len(target)==1:
                    portion.append("Use a continuous take where possible.")
        portion=[s for s in portion if s]
        if not portion and not (has_guide and mode=='仅借运镜'):
            raise ValueError("风格片解析不完整，请重新执行或选原片直接参考。")
        notes.extend(portion)
        summary.append(f"普通视频{index} · {mode} · {len(cuts)-1}镜"+(" · 白模优先控制机位" if has_guide else ""))
    if has_guide and mode=="仅借运镜":
        summary=["原片运镜与白模同开，按白模执行"]
    return " ".join(notes),"；".join(summary)

def style_result(text,notes,report):
    if not report:return text
    # Keep the validated treatment in H3, not just in the LLM's creative brief.
    if notes and re.search(r"(?im)^detailed_description\s*[:：]",text):
        text=re.sub(r"(?im)^detailed_description\s*[:：]",lambda m:"Photographic treatment: "+notes+"\n\n"+m[0],text,count=1)
    return re.sub(r"(?im)^(intent_cn\s*[:：][^\n]*)",lambda m:m[1]+"  "+report,text,count=1)

def commercial_content(prompt,duration,images,details,slot):
    from .media import tensor_frame_data_url,tensor_frame_grid_data_url
    # Reference pixel budget only affects director analysis. Keep the original H3 files.
    result=[text_content(f"User request:\n{prompt}\n\nTarget duration: {duration:.2f} seconds.")]
    for i,x in enumerate(images,1):
        name="sole source of the hero product" if i==1 else "identify its role from the user request and visible content"
        result.append(text_content(f"<Picture {i}>: {name}."))
        limit=1024 if i==1 else (768 if len(images)<=3 else 512)
        result.append({"type":"image_url","image_url":{"url":tensor_frame_data_url(x,max_edge=limit),"detail":"auto"}})
    for i,(frames,n,seconds,groups) in enumerate(details,1):
        if slot==i:
            result.append(text_content(f"<Video {i}>: silent geometry. A separate camera analysis supplies all timed shots. Not an appearance, scenery, speech or color reference."))
            continue
        result.append(text_content(f"<Video {i}>: ordinary source, {seconds:.2f}s. The product always comes from Picture 1."))
        ids=[item for group in groups for item in group]
        if not ids:ids=[0]
        if len(ids)>12:ids=[ids[i] for i in np.linspace(0,len(ids)-1,12).astype(int)]
        for j in range(0,len(ids),4):
            result.append({"type":"image_url","image_url":{"url":tensor_frame_grid_data_url(frames,ids[j:j+4],max_edge=704),"detail":"auto"}})
    return result

def hero_note(llm,images,params,complete,reply):
    # This pass cannot see the sample footage, set, actor, or user copy.
    from .media import image_content
    messages=[{"role":"system","content":"Inspect merchandise only. In one English sentence identify the single product category, shape, dominant colors, visible functional parts and legible branding. No inferred specifications or contents. If multiple views show the same item describe it once. No creative additions, no labels."},{"role":"user","content":[image_content(images[0])]}]
    response,_=complete(llm,messages,{**params,"temperature":.1,"max_tokens":115})
    note=re.sub(r"[\n<>]"," ",reply(response))[:420].strip()
    return "图1商品独立观察（优先于样片和附图，保留名称、结构与色块）："+note if note else ""


def _audio_role(brief):
    if re.search(r"音频\s*[一二三123]|<Audio \d+>|原声|(?:参考|沿用|模仿|跟随|按照|使用).{0,7}(?:声音|声线|音色|语调|口音|语速|嗓音|配音)|(?:录音|音频).{0,8}(?:声音|声线|音色|人声|说话|配音)|voice reference|speaker reference",brief,re.I):
        return "explicit"
    if re.search(r"环境(?:声|音)|风声|街边的风|雨声|水声|音效|拟音|脚步声|ambient|foley",brief,re.I):
        return "ambient"
    return "neutral"


def director_brief(prompt):
    # Unassigned audio must not become a speaker simply because a face is visible.
    head,sep,tail=prompt.partition("用户说明：")
    if not sep or "<Audio " not in head or _audio_role(tail.partition("\nAD_SOUND_SETTINGS=")[0])=="explicit":
        return prompt
    return "".join(line for line in head.splitlines(keepends=True) if "<Audio " not in line)+sep+tail


def sound_refs(text,prompt,mode):
    header,sep,brief=prompt.partition("用户说明：")
    keys=list(dict.fromkeys(re.findall(r"<Audio [1-9]\d*>",header)))
    if not sep or not keys or mode=="MUTE":
        return text
    role=_audio_role(brief.partition("\nAD_SOUND_SETTINGS=")[0])
    if role!="explicit":
        # Keep dialogue, shots and sound effects; discard unrequested binding clauses.
        text=re.sub(r"(?im)(?<!\S)<Audio \d+>\s+(?:is|provides|serves as|represents|defines|supplies|should|will)[^.\n<>]*\.?", "",text)
        text=re.sub(r"(?i)\s*(?:(?:as|from|using|in|via|of|to|on|by|with)\s+)?<Audio \d+>", "",text)
    missing=[x for x in keys if x not in text]
    if missing:
        direction={"ambient":"environment and foley only, not a speaker identity",
                   "neutral":"general sound context only, independent of the speaking characters",
                   "explicit":"the requested sound roles"}[role]
        msg="Use "+", ".join(missing)+" for "+direction+"."
        text=re.sub(r"(?im)^(retention_analysis\s*[:：])",lambda m:m[0]+"\n"+msg+"\n",text,count=1)
    return text
