"""Persisted idea -> outline -> prose chapters using the existing llama runtime."""
import hashlib
import json
import time


def write_novel(db, ask, llm, project_id, idea, style, seed, count, settings, direction, density, references=None, reference_inspector=None):
    idea=idea.strip()
    if not idea:raise ValueError('请先输入一句话创意或故事要求。')
    if not 1<=count<=36:raise ValueError('本次小说章节数请选择1到36章；已有长篇小说可直接上传，不受此章节数限制。')
    key=hashlib.sha256(json.dumps([idea,style,seed,count],ensure_ascii=False).encode()).hexdigest()
    data=db.store(project_id)
    if data and not data.get('novel'):raise ValueError('这部作品已有漫画规划，请点击“新建作品”再创作新小说。')
    if data and data['novel']['fingerprint']!=key:raise ValueError('这个作品已绑定另一份创意或章节设置，请新建作品，原稿会保留。')
    if data and data['novel']['status']=='ready' and data['novel'].get('causal_audit_complete'):return data
    if not data:
        data={'version':2,'id':project_id,'title':'新小说','source':idea,'style':style,'seed':seed,'panels_per_page':density,
              'status':'writing','characters':[],'pages':[],'chunks_done':0,'chunks_total':0,'created_at':time.time(),
              'comic_settings':settings,'comic_direction':direction,'novel':{'idea':idea,'fingerprint':key,'count':count,'chapters':[],'status':'writing','continuity':''}}
        data['reference_inputs']=db.capture_references(project_id,references or {})
        db.write(project_id,data)
    novel=data['novel']
    if not novel.get('references_inspected'):
        novel['reference_facts']=reference_inspector() if reference_inspector else ''
        novel['references_inspected']=True;db.write(project_id,data)
    if not novel.get('outline'):
        result=ask(llm,'NOVEL_OUTLINE',{'idea':idea,'chapter_count':count,'creative_preferences':settings,'supplement':style,'visual_reference_facts':novel.get('reference_facts','')},seed+410000,6000)
        if not isinstance(result.get('chapters'),list) or len(result['chapters'])!=count or not str(result.get('title','')).strip():
            raise ValueError('小说大纲的章节数不完整，已有作品保留，请继续创作重试。')
        novel['outline']=result;data['title']=result['title'];db.write(project_id,data)
    for index in range(len(novel['chapters']),count):
        if db.is_paused(project_id):return data
        result=ask(llm,'NOVEL_CHAPTER',{'idea':idea,'outline':novel['outline'],'chapter_index':index+1,'chapter':novel['outline']['chapters'][index],
            'visual_reference_facts':novel.get('reference_facts',''),
            'previous_continuity':novel['continuity'],'previous_ending':novel['chapters'][-1]['text'][-1400:] if novel['chapters'] else '',
            'is_final':index==count-1,'instruction':'写完整小说正文，不是大纲或分镜。每章约700到1100个汉字，动作与对白连贯，最后一章完成结局。'},seed+410001+index,5000)
        text=str(result.get('text','')).strip()
        if len(text)<350:raise ValueError(f'第{index+1}章正文过短，尚未保存此章；已完成章节保留，请继续创作。')
        chapter={'index':index+1,'title':str(result.get('title',novel['outline']['chapters'][index].get('title',f'第{index+1}章'))),'text':text}
        novel['chapters'].append(chapter);novel['continuity']=str(result.get('continuity',''))
        novel['text']='《'+data['title']+'》\n\n'+'\n\n'.join(f'第{c["index"]}章 {c["title"]}\n{c["text"]}' for c in novel['chapters'])
        db.write(project_id,data)
        print(f'[连续漫画] 小说正文 {index+1}/{count}章，累计{len(novel["text"])}字',flush=True)
    if not novel.get('causal_audit_complete'):
        data['status']='writing';novel['status']='auditing';db.write(project_id,data)
        novel.setdefault('before_audit',json.loads(json.dumps(novel['chapters'],ensure_ascii=False)))
        passes=[('audit_next',450000,'核查时间、年龄、物件持有、人物知情来源与章节衔接。'),
                ('causal_next',460000,'逐个核查每个结果的触发动作是否已写出，动作发起者和物件是否确实在同一地点，装置或通信的作用是否有正文建立的条件。不能凭空假设远程控制、自动感应、提前知情等能力；物件移动后原地点不能继续操作同一物件。优先补齐简单可信的动作，不用新增神奇能力来解释漏洞。核对角色外貌服装与指定角色参考是否冲突。')]
        for checkpoint,offset,focus in passes:
            for begin in range(novel.get(checkpoint,0),count,4):
                if db.is_paused(project_id):return data
                end=min(begin+4,count)
                result=ask(llm,'NOVEL_AUDIT',{'idea':idea,'outline':novel['outline'],'chapters':novel['chapters'][begin:end],
                    'visual_reference_facts':novel.get('reference_facts',''),'audit_focus':focus,
                    'previous_ending':novel['chapters'][begin-1]['text'][-1500:] if begin else '',
                    'instruction':'依据全书大纲核查本组章节。严格执行audit_focus。只返回本组有错误的章节，逐章给出完整修正文，不改变章节数、主题和结局。'},seed+offset+begin,14000)
                corrections=result.get('corrections',[])
                if not isinstance(corrections,list):raise ValueError('小说一致性核对返回格式错误，原稿保留，请继续创作。')
                revised=json.loads(json.dumps(novel['chapters'],ensure_ascii=False));seen=set()
                for correction in corrections:
                    idx=correction.get('chapter_index');content=str(correction.get('text','')).strip()
                    if not isinstance(idx,int) or not begin+1<=idx<=end or idx in seen or len(content)<350:
                        raise ValueError('小说一致性修正不完整，原稿保留，请继续创作。')
                    seen.add(idx);revised[idx-1]['text']=content
                novel['chapters']=revised;novel[checkpoint]=end
                novel.setdefault('audit_issues',[]).extend({'pass':checkpoint,'chapter_index':c['chapter_index'],'issue':c.get('issue','')} for c in corrections)
                db.write(project_id,data)
        novel['audit_complete']=True;novel['causal_audit_complete']=True
        novel['text']='《'+data['title']+'》\n\n'+'\n\n'.join(f'第{c["index"]}章 {c["title"]}\n{c["text"]}' for c in novel['chapters'])
    novel['status']='ready';data['status']='novel_ready';db.write(project_id,data)
    return data
