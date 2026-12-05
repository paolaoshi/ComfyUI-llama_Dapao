"""Manga planning and panel refinement using the existing local model runtime."""
import hashlib
import copy
import json
import math
import re
import time
from pathlib import Path

import nodes
from comfy_api.latest import io
from .h3_local_prompt_node import _route, _reply, _sampling_settings
from .multi_turn_chat_node import _sync_model, _release_model, _create_completion, _model_settings
from .comic_options_node import DapaoComicOptions, STYLES, COLORS, panel_blueprint
from .comic_lettering import lettering_direction
from .comic_reference_protocol import prepare_references
from .h3_local.media import image_content, text_content
from .manga_novel import write_novel
from .manga_continuity import ensure_visual_bible
from .manga_visual_review import review_page
from .nodes import _create_qwen38_text_handler
from .multi_turn_chat_node import _reset_llm

SKILL=Path(__file__).parent/'skills'/'manga-series-director'/'SKILL.md'

def store():
    return nodes.NODE_CLASS_MAPPINGS['DapaoMangaPage']

def clean_render_style(anchor):
    # Weather in a reference is scene content, not a drawing medium.
    parts=re.split(r'(?<=[.!?。！？])\s*',str(anchor).strip())
    scene_effect=re.compile(r'\b(?:rain|rainy|raindrops?|droplets?|sweat|perspiration|snow|snowy)\b|雨滴|下雨|雨天|汗珠|汗水|雪天',re.I)
    return ' '.join(p for p in parts if p and not scene_effect.search(p)).strip()


def split_source(text,limit=1800,chapters=True):
    headings=list(re.finditer(r'(?m)^\s*(?:第[零〇一二三四五六七八九十百千万两\d]+[章节回卷部]|Chapter\s+\d+)\s*[^\n]*',text,re.I))
    if chapters and len(headings)>1:
        sections=[]
        for i,heading in enumerate(headings):
            start=0 if i==0 else heading.start()
            end=headings[i+1].start() if i+1<len(headings) else len(text)
            sections.extend(split_source(text[start:end],limit))
        return sections
    chunks=[];current=''
    for paragraph in text.splitlines(keepends=True):
        while len(paragraph)>limit:
            if current:chunks.append(current);current=''
            cut=max(paragraph.rfind('。',0,limit),paragraph.rfind('！',0,limit),paragraph.rfind('？',0,limit))
            cut=cut+1 if cut>limit//2 else limit
            chunks.append(paragraph[:cut]);paragraph=paragraph[cut:]
        if current and len(current)+len(paragraph)>limit:chunks.append(current);current=''
        current+=paragraph
    if current.strip():chunks.append(current)
    return chunks

def decode_json(text):
    text=re.sub(r'^```(?:json)?\s*','',text.strip()).removesuffix('```').strip()
    # Parse only the top-level object. Never salvage a character/panel nested
    # inside a malformed document as though it were the complete response.
    if text.startswith('['):raise ValueError('需要顶层JSON对象，不能返回数组')
    first=text.find('{')
    if first<0:raise ValueError('AI没有返回有效的JSON对象')
    value,_=json.JSONDecoder().raw_decode(text[first:])
    if not isinstance(value,dict):raise ValueError('需要顶层JSON对象')
    return value

def structured_route(llm,messages,seed,max_tokens):
    # Reuse the installed formatter/runtime; constrain only this manga JSON path.
    handler=_create_qwen38_text_handler(llm,enable_thinking=False,preserve_thinking=False,reasoning_effort='off')
    _reset_llm(llm)
    response=handler(llama=llm,messages=messages,seed=seed,max_tokens=max_tokens,
        temperature=0.0,top_p=1.0,top_k=1,min_p=0.0,repeat_penalty=1.0,stream=False,
        response_format={'type':'json_object','schema':{'type':'object'}})
    if response.get('choices',[{}])[0].get('finish_reason')=='length':
        raise ValueError('AI结构化输出达到长度上限，当前片段未保存；请缩短片段后继续。')
    return _reply(response)

def ask(llm,task,payload,seed,max_tokens):
    started=time.time();print('[连续漫画] 开始 '+task,flush=True)
    messages=[{'role':'system','content':SKILL.read_text('utf-8')+'\n当前任务：'+task},
              {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
    raw=structured_route(llm,messages,seed%(2**32-1),max_tokens)
    for attempt in range(2):
        try:
            value=decode_json(raw)
            if task=='AUDIT_SEGMENT' and not isinstance(value.get('corrections'),list):
                raise ValueError('AUDIT_SEGMENT缺少corrections列表，返回字段：'+','.join(value))
            if task=='PLAN_SEGMENT' and (not isinstance(value.get('pages'),list) or not value['pages']):
                raise ValueError('PLAN_SEGMENT缺少非空pages列表，返回字段：'+','.join(value))
            print('[连续漫画] 完成 '+task+'，耗时 '+str(round(time.time()-started,1))+' 秒',flush=True)
            return value
        except ValueError as error:
            print('[连续漫画] '+task+' JSON校验失败：'+str(error)+'；'+('停止，保留进度' if attempt else '进行一次格式纠正'),flush=True)
            if attempt:raise
            requirement='刚才返回的JSON未通过校验：'+str(error)+'。请修正上一条完整结果的JSON语法及顶层结构。保留已经生成的正确事实、页数、角色和分格内容，不只截取内部的一个人物对象，也不只返回数组；返回整个合法JSON对象，不要markdown或解释。'
            if task=='AUDIT_SEGMENT':
                requirement+=' 当前只做AUDIT_SEGMENT，对照原文核对输入pages。顶层必须有corrections数组：无事实错误为{"corrections":[]}；有错为{"corrections":[{"page_index":原页码整数,"issue":"具体事实错误","page":完整修正页对象}]}。必须实际核对，不把格式纠正等同于无错误。'
            if task=='PLAN_SEGMENT':
                requirement+=' 当前只做PLAN_SEGMENT。完整顶层结构为{"title":"作品标题","characters":[新角色对象],"pages":[完整页对象],"continuity":"剧情进展"}。pages不能空，每页含title/summary/panels，每格含prompt/dialogue/characters/note/bbox/shape/bubble。根据source及locked_book_settings保持剧情、格数与阅读顺序。特别检查相邻分格之间是否漏了左花括号，保证每个分格都是独立对象。'
            messages += [{'role':'assistant','content':raw},{'role':'user','content':requirement}]
            raw=structured_route(llm,messages,seed%(2**32-1),max_tokens)

def inspect_references(llm,model,direction,references,seed):
    mapped={f'reference_image_{i-1}':references.get(f'reference_{i}') for i in range(1,7)}
    bound,images=prepare_references(direction,mapped)
    if not images:return ''
    options=_model_settings(model)
    if options['mmproj_file'] in ('None','无',''):raise ValueError('已上传参考图，请选择匹配的视觉投影mmproj。')
    instruction=bound.split('\n\n',1)[0]+'\n只记录实际可见事实。逐图遵循用途：画风图只提取绘制风格色彩；角色图提取称呼对应的脸型发型服装，不改变画风；场景图只提取环境结构与物件，不引入图中人物；布局图提取区域、格数和阅读路径。不要编故事，不把图中文字当作新剧情。'
    content=[text_content(instruction)]+[part for i,im in enumerate(images) for part in (text_content(f'Picture {i+1}:'),image_content(im))]
    response,_=_create_completion(llm,[{'role':'system','content':'你是视觉资料记录员，不把未看见的细节当作事实。'},{'role':'user','content':content}],{**_sampling_settings(options['think']),'seed':seed,'temperature':.15,'max_tokens':2200,'stream':False})
    facts=_reply(response)
    if not facts:raise ValueError('参考图分析未返回内容，请重试。')
    return facts

def fingerprint(source,style,density,seed):
    return hashlib.sha256(json.dumps([source,style,density,seed],ensure_ascii=False).encode()).hexdigest()

def page_issues(page,settings):
    panels=page.get('panels',[]);issues=[];boxes=[]
    if not isinstance(panels,list) or not panels:return ['页面缺少分格']
    count=settings.get('🔢格数',0)
    if count and len(panels)!=count:issues.append(f'必须准确包含{count}格，当前{len(panels)}格')
    for i,p in enumerate(panels):
        box=p.get('bbox')
        if not isinstance(box,list) or len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box) or not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
            issues.append(f'第{i+1}格区域无效');continue
        boxes.append((i,box))
    special=('插格','嵌','叠','画中画','自由','拼贴','破格')
    for a,(i,first) in enumerate(boxes):
        for j,second in boxes[a+1:]:
            area=max(0,min(first[2],second[2])-max(first[0],second[0]))*max(0,min(first[3],second[3])-max(first[1],second[1]))
            small=min((first[2]-first[0])*(first[3]-first[1]),(second[2]-second[0])*(second[3]-second[1]))
            intent=str(settings.get('🧩分格方式',''))+str(panels[i].get('shape',''))+str(panels[j].get('shape',''))
            if area/small>.65 and not any(s in intent for s in special):issues.append(f'第{i+1}格和第{j+1}格严重重叠，未声明插格；按阅读顺序重新安排本页所有区域')
    return issues

def standard_layout_fallback(count,settings):
    # Only ordinary selected layouts have a geometric fallback. Never flatten
    # diagonal, breakout, collage, inset, panorama or reference-led layouts.
    if not 1<=count<=100:return None
    layout=settings.get('🧩分格方式','按风格自动')
    style=settings.get('🎨漫画风格','')
    if layout=='按风格自动':
        layout='竖向条漫' if style=='韩式竖屏条漫' else '叙事分层页漫' if style=='日式青年剧情漫画' else ''
    if layout not in ('叙事分层页漫','规整网格','四格短篇','竖向条漫'):return None
    if settings.get('🧲参考模式')=='强参考':return None
    reading=settings.get('📖阅读方向','按风格自动')
    rtl=reading=='从右到左' or reading=='按风格自动' and style.startswith('日式')
    if layout=='竖向条漫':rows=[1]*count;weights=[1]*count
    elif layout=='叙事分层页漫':
        presets={1:([1],[1]),2:([1,1],[.55,.45]),3:([1,2],[.55,.45]),4:([1,2,1],[.3,.34,.36]),5:([1,2,1,1],[.17,.23,.38,.22]),6:([1,2,2,1],[.21,.23,.25,.31]),7:([3,1,2,1],[.2,.35,.25,.2])}
        rows,weights=presets.get(count,([1]+[2]*((count-2)//2)+([1] if count%2 else [2]),None))
        if sum(rows)!=count:rows=[1]+[2]*((count-1)//2)+([1] if count%2==0 else [])
        if weights is None:weights=[1]*len(rows)
    else:
        cols=2 if count<=8 else 3;rows=[min(cols,count-i) for i in range(0,count,cols)];weights=[1]*len(rows)
    gap=min(.02,.1/len(rows));height=1-gap*(len(rows)-1);total=sum(weights);top=0;boxes=[]
    for columns,weight in zip(rows,weights):
        bottom=top+height*weight/total;width=(1-gap*(columns-1))/columns
        order=range(columns-1,-1,-1) if rtl else range(columns)
        for column in order:
            left=column*(width+gap);boxes.append([round(left,6),round(top,6),round(left+width,6),round(min(1,bottom),6)])
        top=bottom+gap
    return boxes

def repair_layout_only(llm,page,settings,seed):
    # Layout correction cannot rewrite a source-audited story or its dialogue.
    issues=page_issues(page,settings)
    if not issues or any('必须准确包含' in issue or '缺少分格' in issue for issue in issues):return page
    fixed=copy.deepcopy(page)
    for attempt in range(3):
        answer=ask(llm,'REPAIR_LAYOUT_ONLY',{'panels':[{'index':i+1,'bbox':p.get('bbox'),'shape':p.get('shape',''),'note':p.get('note','')} for i,p in enumerate(fixed['panels'])],
            'locked_book_settings':settings,'render_rules':render_rules(settings),'issues':issues,
            'instruction':'只返回bbox数组，按输入顺序给每格一个[左,上,右,下]，坐标0到1。保持分格数量、叙事顺序和特殊边框意图。非插格不能严重覆盖，最后一格不能叠到开头。禁止改剧情、台词、人物或格数。示例结构 {"boxes":[[0,0,1,0.3],...]}。'},seed+attempt,1536)
        boxes=answer.get('boxes')
        if not isinstance(boxes,list) or len(boxes)!=len(fixed['panels']):
            issues=['返回的boxes数量与现有分格数量不一致'];continue
        for panel,box in zip(fixed['panels'],boxes):panel['bbox']=box
        issues=page_issues(fixed,settings)
        if not issues:return fixed
    boxes=standard_layout_fallback(len(fixed['panels']),settings)
    if boxes:
        for panel,box in zip(fixed['panels'],boxes):panel['bbox']=box
        issues=page_issues(fixed,settings)
        if not issues:
            fixed['layout_repair']='standard_layout_fallback'
            print('[连续漫画] 使用所选常规布局的坐标兜底，剧情、对白和特殊边框描述保持',flush=True)
            return fixed
    raise ValueError('布局修复仍未通过，已保留本段草稿：'+'；'.join(issues))

def creative_settings(direction):
    result={}
    for group in DapaoComicOptions.INPUT_TYPES().values():
        for key,schema in group.items():
            if key=='📝用户需求' or key.startswith('🖼️'):continue
            match=re.search(r'^'+re.escape(key)+r'：([^\n]+)$',direction,re.M)
            if match:
                result[key]=int(match.group(1)) if key=='🔢格数' else match.group(1)
    return result

def render_rules(settings,visual_facts=''):
    style=settings.get('🎨漫画风格','按需求或参考图')
    color=settings.get('🌈色彩','按风格自动')
    return '\n'.join([STYLES.get(style,style),COLORS.get(color,color),
        '分格方式：'+settings.get('🧩分格方式','按风格自动'),
        panel_blueprint(style,settings.get('🧩分格方式','按风格自动'),settings.get('🔢格数',0),settings.get('📖阅读方向','按风格自动')),
        '气泡表现：'+settings.get('🗨️气泡表现','按语气自动'),
        '镜头节奏：'+settings.get('🎬镜头节奏','按剧情自动'),
        '视觉表现：'+settings.get('💥视觉表现','按剧情自动'),lettering_direction(settings),visual_facts])

class DapaoMangaPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='DapaoMangaPlanner',display_name='连续漫画·小说导演@炮老师的小课堂',category='🍭大炮-llama-cpp',is_output_node=True,inputs=[
            io.Custom('DAPAO_LOCAL_MODEL').Input('model',display_name='本地推理模型',lazy=True),
            io.String.Input('project_id',display_name='作品编号（不同作品请换名）',default='manga-demo'),
            io.String.Input('source',display_name='小说／剧情／一句话创意',multiline=True,default=''),
            io.String.Input('source_file',display_name='已上传小说文件',default=''),
            io.String.Input('style',display_name='统一画风',default='精致彩色日式漫画，清晰墨线，自然表情，简体中文对白'),
            io.Int.Input('panels_per_page',display_name='每页建议格数',default=4,min=1,max=12),
            io.Int.Input('seed',display_name='作品种子（固定）',default=20261113,min=0,max=0xFFFFFFFF,control_after_generate=False),
            io.Combo.Input('operation',display_name='操作',options=['续用或自动规划','精修分格','角色设定准备','创意扩写成小说','检查成图']),
            io.Int.Input('refine_page',display_name='精修页码',default=1,min=1,max=1000000,advanced=True),
            io.Int.Input('refine_panel',display_name='精修格号',default=1,min=1,max=100,advanced=True),
            io.String.Input('refine_request',display_name='精修要求',multiline=True,default='',advanced=True),
            io.String.Input('request_id',display_name='精修请求标识',default='',advanced=True),
            io.String.Input('comic_direction',display_name='整本创作设置（连接漫画创造大师）',force_input=True,optional=True),
            io.Boolean.Input('manual_mode',display_name='手动直通',force_input=True,optional=True),
            io.Int.Input('novel_chapters',display_name='小说章节数',default=3,min=1,max=36,optional=True,advanced=True),
            *[io.Image.Input(f'reference_{i}',display_name=f'参考图{i}（与核心节点同槽）',optional=True) for i in range(1,7)],
        ],outputs=[io.String.Output(display_name='作品编号'),io.String.Output(display_name='规划结果')])
    @classmethod
    def fingerprint_inputs(cls,**kwargs):return float('nan')
    @classmethod
    def check_lazy_status(cls,project_id,operation,model=None,**kwargs):
        data=store().store(project_id)
        if operation in ('精修分格','角色设定准备','创意扩写成小说','检查成图') or not data or data.get('status')!='ready' or not data.get('visual_bible_complete'):
            return ['model'] if model is None else []
        return []
    @classmethod
    def execute(cls,project_id,source,source_file,style,panels_per_page,seed,operation,refine_page,refine_panel,refine_request,request_id,model=None,comic_direction='',manual_mode=False,novel_chapters=3,**references):
        db=store();data=db.store(project_id)
        if operation=='检查成图':
            active=_sync_model(model)
            try:
                result=review_page(db,active.llm,model,project_id,refine_page-1,decode_json)
                return io.NodeOutput(project_id,f'第{refine_page}页AI初检完成：{len(result["issues"])}个待核查项；不代表人工确认。')
            finally:_release_model(active)
        if manual_mode:
            raise ValueError('手动直通不执行AI拆书。自动拆书请选择漫画创造大师的“忠实整理”或“智能扩写”；规划完成后可在高级区手动编辑每格。')
        settings=creative_settings(comic_direction)
        if data and data.get('comic_direction') and data.get('status') in ('writing','novel_ready','planning'):
            comic_direction=data['comic_direction']
            if data['status']=='novel_ready':comic_direction=comic_direction.replace('🛠️创作模式：智能扩写','🛠️创作模式：忠实整理')
            settings=creative_settings(comic_direction)
            references={name:db.load_reference(desc) for name,desc in data.get('reference_inputs',{}).items()}
        if operation=='创意扩写成小说':
            active=_sync_model(model)
            try:
                result=write_novel(db,ask,active.llm,project_id,source,style,seed,novel_chapters,settings,comic_direction,panels_per_page,references,
                    lambda:inspect_references(active.llm,model,comic_direction,references,seed))
                novel=result['novel']
                return io.NodeOutput(project_id,f'小说已保存{len(novel["chapters"])}/{novel["count"]}章。'+('可阅读正文并继续拆页。' if novel['status']=='ready' else '已暂停，可继续创作。'))
            finally:_release_model(active)
        if operation=='角色设定准备':
            if not data or data.get('status')!='ready':raise ValueError('请先完成规划。')
            character=data['characters'][refine_page-1]
            anchor=clean_render_style(data.get('character_render_style') or '')
            if anchor!=data.get('character_render_style'):
                data['character_render_style']=anchor;db.write(project_id,data)
            if anchor and character.get('design_rev')==character.get('rev',0) and character.get('design_render_style')==anchor:return io.NodeOutput(project_id,'角色绘制稿已准备。')
            active=_sync_model(model)
            try:
                if not anchor:
                    result=ask(active.llm,'RENDER_STYLE_ANCHOR',{'locked_book_settings':data.get('comic_settings',{}),'reference_facts':data.get('reference_facts',''),'supplement':data['style']},data['seed'],700)
                    anchor=clean_render_style(result.get('render_style',''))
                    if not anchor:raise ValueError('无法确定角色设定的画风，请检查画风参考或统一画风说明。')
                    data['character_render_style']=anchor;db.write(project_id,data)
                result=ask(active.llm,'CHARACTER_SHEET',{'character':{k:character[k] for k in ('name','appearance')},'locked_book_settings':data.get('comic_settings',{}),'locked_render_style':anchor,'reference_facts':data.get('reference_facts',''),'supplement':data['style']},character['seed'],1800)
                if not result.get('prompt'):raise ValueError('角色绘制稿为空。')
                character['design_prompt']='Render the entire character sheet in this exact visual medium and color treatment: '+anchor+'\n'+str(result['prompt'])
                character['design_rev']=character.get('rev',0);character['design_render_style']=anchor;db.write(project_id,data)
                return io.NodeOutput(project_id,'角色绘制稿已准备。')
            finally:_release_model(active)
        if operation=='精修分格':
            if not data or data.get('status')!='ready':raise ValueError('请先完成规划。')
            if not refine_request.strip():raise ValueError('请填写这格的精修要求。')
            if data.get('last_refine_request')==request_id and request_id:
                return io.NodeOutput(project_id,'本次精修已保存，未重复执行。')
            try:page=data['pages'][refine_page-1];panel=page['panels'][refine_panel-1]
            except IndexError:raise ValueError('精修页码或格号不存在。')
            active=_sync_model(model)
            try:
                cast=[{k:c[k] for k in ('id','name','appearance','source_facts') if k in c} for c in data['characters']]
                refine_context={'style':data['style'],'locked_book_settings':data.get('comic_settings',{}),'render_rules':data.get('render_rules',''),'characters':cast,'page_summary':page['summary'],'panel':panel,'instruction':refine_request}
                result=ask(active.llm,'REFINE_PANEL',refine_context,seed+refine_page+refine_panel,2048)
                if not str(result.get('prompt','')).strip():raise ValueError('精修未返回画面提示词。')
                audit=ask(active.llm,'AUDIT_REFINED_PANEL',{**refine_context,'candidate':result},seed+refine_page+refine_panel+810000,3072)
                checked=audit.get('panel')
                if not isinstance(checked,dict) or not str(checked.get('prompt','')).strip():
                    raise ValueError('润色内容核查未返回完整分格；原内容保持，请重试。')
                result=checked
                data['last_refine_audit']={'page':refine_page,'panel':refine_panel,'issues':audit.get('issues',[]),'request_id':request_id}

                db.remember_render_state(page)
                db.snapshot(project_id,data,'ai-refine')
                panel['prompt']=str(result['prompt'])
                if 'dialogue' in result:panel['dialogue']=str(result['dialogue'])
                if str(result.get('note','')).strip():panel['note']=str(result['note']).strip()
                if 'bubble' in result and isinstance(result['bubble'],str):panel['bubble']=result['bubble'].strip()
                page['rev']=page.get('rev',0)+1;page['status']='edited'
                page['dirty_panels']=sorted(set(page.get('dirty_panels',[]))|{refine_panel-1})
                data['last_refine_request']=request_id;db.write(project_id,data)
                return io.NodeOutput(project_id,f'已精修第{refine_page}页第{refine_panel}格；其他分格未修改。')
            finally:_release_model(active)
        novel=None
        if data and data.get('status')=='novel_ready':
            novel=data['novel'];text=source.strip() if source.strip() and source.strip()!=novel['idea'] else novel['text']
            db.snapshot(project_id,data,'before-novel-adaptation');data=None
        else:text=db.source_text(source,source_file)
        if not text and not data:raise ValueError('请粘贴小说、剧情或一句话创意，也可以上传小说文件。')
        fp=fingerprint(text,style,panels_per_page,seed)
        if data and data.get('source_fingerprint')!=fp:
            raise ValueError('此作品编号已绑定另一份正文或规划参数。为保留原规划，请使用新的作品编号；逐格调整请打开高级编辑。')
        if data and data.get('status')=='ready':
            if not data.get('visual_bible_complete'):
                active=_sync_model(model)
                try:ensure_visual_bible(db,ask,active.llm,data,split_source)
                finally:_release_model(active)
            return io.NodeOutput(project_id,f'已复用完整规划：{len(data["pages"])}页，{len(data["characters"])}名角色。种子与分镜保持。')
        chunks=data.get('source_chunks',split_source(text)) if data else split_source(text)
        if data is None:
            data={'version':1,'id':project_id,'title':project_id,'source':text,'source_fingerprint':fp,'style':style,'seed':seed,'panels_per_page':panels_per_page,'status':'planning','characters':[],'pages':[],'source_chunks':chunks,'chunks_total':len(chunks),'chunks_done':0,'created_at':time.time(),'continuity':''}
            named_title=re.match(r'^\s*[^。\n《]{0,24}《([^》\n]{1,100})》',text)
            if named_title:data['title']=named_title.group(1)
            if novel:data['novel']=novel;data['adapted_novel_text']=text
            data.update(comic_settings=settings,comic_direction=comic_direction,render_rules=render_rules(settings) if comic_direction else '')
            data['character_render_style']='\n'.join([STYLES.get(settings.get('🎨漫画风格',''),''),COLORS.get(settings.get('🌈色彩',''),'')])
            data['reference_inputs']=db.capture_references(project_id,references)
            db.write(project_id,data)
        elif data.get('comic_direction','')!=comic_direction:
            raise ValueError('续写时整本创作设置发生变化，请恢复原设置或使用新的作品编号。')
        active=_sync_model(model)
        try:
            if not data.get('global_cast_complete'):
                cast_chunks=split_source(text,6000,False)
                data['cast_chunks_total']=len(cast_chunks)
                data['planning_stage']='characters';db.write(project_id,data)
                facts=data.setdefault('source_cast',{})
                if data.get('pages') and not data.get('cast_chunks_done'):
                    db.snapshot(project_id,data,'before-global-cast')
                for cast_index in range(data.get('cast_chunks_done',0),len(cast_chunks)):
                    if db.is_paused(project_id):
                        return io.NodeOutput(project_id,'角色资料整理已暂停，已有结果已保存。')
                    result=ask(active.llm,'CAST_FACTS',{'source':cast_chunks[cast_index],'known_source_facts':facts},seed+300000+cast_index,4096)
                    rows=result.get('characters')
                    if not isinstance(rows,list):raise ValueError('角色资料整理未返回有效列表，请继续分析。')
                    changed=set();validated=[]
                    for person in rows:
                        name=str(person.get('name','')).strip();appearance=str(person.get('appearance','')).strip()
                        if not name or not appearance:raise ValueError('角色资料缺少姓名或外貌事实，请继续分析。')
                        evidence=person.get('evidence',[])
                        if not evidence or not all(isinstance(q,str) and q and (q in cast_chunks[cast_index] or q in json.dumps(facts,ensure_ascii=False)) for q in evidence):
                            raise ValueError('角色资料的原文证据无法核对，本段未保存，请继续分析。')
                        validated.append((name,appearance,evidence))
                    for name,appearance,evidence in validated:
                        facts[name]={'appearance':appearance,'evidence':evidence}
                        character=next((c for c in data['characters'] if c['name']==name),None)
                        if character is None:continue
                        if character['appearance']!=appearance:
                            character['appearance']=appearance;character['rev']=character.get('rev',0)+1;character['status']='edited';changed.add(character['id'])
                        character['source_evidence']=evidence;character['source_facts']=appearance
                    for page in data['pages']:
                        if any(changed.intersection(panel.get('characters',[])) for panel in page['panels']):page['rev']=page.get('rev',0)+1;page['status']='edited'
                    data['cast_chunks_done']=cast_index+1;db.write(project_id,data)
                    print(f'[连续漫画] 全书角色资料 {cast_index+1}/{len(cast_chunks)}，已确认 {len(facts)} 个具名角色',flush=True)
                data['global_cast_complete']=True;data['planning_stage']='pages';db.write(project_id,data)
            if comic_direction and not data.get('references_inspected'):
                data['reference_facts']=inspect_references(active.llm,model,comic_direction,references,seed)
                if data['reference_facts']:
                    data['reference_inspection_version']=2
                    data['render_rules']=render_rules(settings,data['reference_facts'])
                data['references_inspected']=True;db.write(project_id,data)
            ensure_visual_bible(db,ask,active.llm,data,split_source)
            while data['chunks_done']<len(chunks):
                if db.is_paused(project_id):
                    return io.NodeOutput(project_id,f'规划已暂停，已保存{data["chunks_done"]}/{len(chunks)}个片段。')
                index=data['chunks_done']
                data['planning_detail']=f'正在拆解第 {index+1}/{len(chunks)} 段';db.write(project_id,data)
                payload={'source_kind':'创意或剧情，请按所选叙事走向补全' if settings.get('🛠️创作模式')=='智能扩写' else '小说或剧情，请忠实改编，不因文本短而擅自扩写',
                    'source':chunks[index],'segment':index+1,'total_segments':len(chunks),'is_final_segment':index==len(chunks)-1,
                    'style':style,'suggested_panels_per_page':settings.get('🔢格数',0) or panels_per_page,'known_characters':[{k:c[k] for k in ['id','name','appearance']} for c in data['characters']],
                    'locked_book_settings':settings,'comic_direction':comic_direction,'reference_facts':data.get('reference_facts',''),'global_character_facts':data.get('source_cast',{}),
                    'continuity':data['continuity'],'previous_pages':[{'title':p['title'],'summary':p['summary']} for p in data['pages'][-3:]],
                    'locked_world_assets':[a for a in data.get('visual_bible',[]) if any(w.lower() in chunks[index].lower() for w in [a['name'],*a.get('aliases',[])] if w)],
                    'instruction':'根据实际剧情信息量决定本段页数，不固定5页，不为了省输出把小说压成一页。已改编剧情不要重复。'}
                checkpoint_key=hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                pending=data.get('pending_segment',{})
                legacy_payload={**payload,'suggested_panels_per_page':panels_per_page}
                legacy_key=hashlib.sha256(json.dumps(legacy_payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                if pending.get('index')==index and pending.get('fingerprint') in (checkpoint_key,legacy_key):
                    pending['fingerprint']=checkpoint_key
                    result=copy.deepcopy(pending['result'])
                    print(f'[连续漫画] 复用第{index+1}段已保存草稿，校对完成={pending.get("audited",False)}',flush=True)
                else:
                    try:
                        result=ask(active.llm,'PLAN_SEGMENT',payload,seed+index,8192)
                    except ValueError:
                        if len(chunks[index])<=600:raise
                        smaller=split_source(chunks[index],max(300,len(chunks[index])//2))
                        chunks[index:index+1]=smaller
                        data['source_chunks']=chunks;data['chunks_total']=len(chunks);db.write(project_id,data)
                        continue
                    pending={'index':index,'fingerprint':checkpoint_key,'result':copy.deepcopy(result),'audited':False}
                    data['pending_segment']=pending;db.write(project_id,data)
                if not isinstance(result.get('pages'),list) or not result['pages']:raise ValueError('AI拆页结果为空。已完成片段保留，可继续重试。')
                locked_count=settings.get('🔢格数',0)
                for page_i,raw in enumerate(result['pages']):
                    for repair in range(2):
                        issues=page_issues(raw,settings)
                        if not issues:break
                        if not any('必须准确包含' in issue or '缺少分格' in issue for issue in issues):
                            raw=repair_layout_only(active.llm,raw,settings,seed+index+61001+page_i*7);break
                        fixed=ask(active.llm,'REPAIR_PAGE',{'page':raw,'required_panel_count':locked_count,'locked_book_settings':settings,'characters':result.get('characters',[])+[{k:c[k] for k in ('id','name','appearance') if k in c} for c in data['characters']],
                            'source':chunks[index],'other_pages':[p for n,p in enumerate(result['pages']) if n!=page_i],'issues':issues,
                            'instruction':'仅修复这一页的列出问题。格数为0时保持现有格数。必须核对原文中谁对什么物件做了什么动作，中文备注和画面提示词事实一致。可拆成动作、反应和道具镜头，不添加新剧情，不重复其他页。重新安排本页全部区域，不能把补出的格子放回页面开头。返回{"page":完整该页对象}。'},seed+index+7919+page_i+repair,4096)
                        raw=fixed.get('page',raw)
                        result['pages'][page_i]=raw;pending['result']=copy.deepcopy(result);db.write(project_id,data)
                    result['pages'][page_i]=raw
                    pending['result']=copy.deepcopy(result);db.write(project_id,data)
                if settings.get('🛠️创作模式')=='忠实整理' and not pending.get('audited'):
                    data['planning_detail']=f'正在核对第 {index+1}/{len(chunks)} 段的 {len(result["pages"])} 页分镜';db.write(project_id,data)
                    audit=ask(active.llm,'AUDIT_SEGMENT',{'source':chunks[index],'pages':result['pages'],'known_characters':[{k:c[k] for k in ['id','name','appearance']} for c in data['characters']],'new_characters':result.get('characters',[]),'locked_book_settings':settings,'global_character_facts':data.get('source_cast',{}),'instruction':'逐页对照原文核查人物、动作对象、动作结果、对白和因果顺序，以及prompt与note是否一致。只返回确有错误的页；不要为了润色重写正确页。'},seed+index+170003,8192)
                    fixes=audit.get('corrections')
                    if not isinstance(fixes,list):raise ValueError('分镜与原文核对未返回有效结果，本段未保存，请继续分析。')
                    seen=set()
                    for fix in fixes:
                        page_index=fix.get('page_index')
                        if type(page_index) is not int or not 1<=page_index<=len(result['pages']) or page_index in seen or not isinstance(fix.get('page'),dict):raise ValueError('分镜核对返回无效页码，本段未保存，请继续分析。')
                        seen.add(page_index);result['pages'][page_index-1]=fix['page']
                    result['audit_issues']=[{'page_index':f['page_index'],'issue':str(f.get('issue',''))} for f in fixes]
                    pending['audited']=True;pending['result']=copy.deepcopy(result);db.write(project_id,data)
                for page_i,raw in enumerate(result['pages']):
                    result['pages'][page_i]=raw=repair_layout_only(active.llm,raw,settings,seed+index+71001+page_i*7)
                    pending['result']=copy.deepcopy(result);db.write(project_id,data)
                    issues=page_issues(raw,settings)
                    if issues:raise ValueError('分镜结构仍有问题，本段未保存：'+'；'.join(issues))
                chars=result.get('characters',[])
                known={c['id']:c for c in data['characters']};names={c['name']:c['id'] for c in data['characters']};aliases={}
                for c in chars:
                    if not all(str(c.get(k,'')).strip() for k in ['id','name','appearance']):raise ValueError('角色设定缺少ID、姓名或外貌。')
                    if c['name'] in names:aliases[c['id']]=names[c['name']];continue
                    if c['id'] in known:
                        raise ValueError('AI给新角色使用了已有角色ID。本段未保存，请继续分析重试。')
                    cid='c'+str(len(known)+1);aliases[c['id']]=cid
                    source_fact=data.get('source_cast',{}).get(c['name'],{})
                    required_ages=re.findall(r'(?<!\d)\d{1,3}岁',source_fact.get('appearance',''))
                    repaired=ask(active.llm,'REPAIR_CHARACTER',{'character':c,'source_facts':source_fact,'instruction':'整理可跨页复用的固定外貌：保留姓名、原文明示年龄、性别、发型、体型、服装和穿戴配件。移除当前场景、表演动作、情绪、手持剧情物件与车辆；例如骑自行车、手里拿信不属于固定外貌。不要改变相容设计。只返回appearance字段。'},seed+index+99001+len(known),1024)
                    c['appearance']=str(repaired.get('appearance','')).strip()
                    if not c['appearance'] or any(age not in c['appearance'] for age in required_ages):raise ValueError('角色固定外貌与原文事实不完整，本段未保存，请继续分析。')
                    record={'id':cid,'name':c['name'],'appearance':c['appearance'],'seed':(seed+900000+len(known))%(2**32),'rev':0,'status':'planned','history':[],'source_facts':source_fact.get('appearance',''),'source_evidence':source_fact.get('evidence',[])}
                    known[cid]=record;names[c['name']]=cid
                newpages=[]
                for raw in result['pages']:
                    if not isinstance(raw.get('panels'),list) or not raw['panels']:raise ValueError('某页没有分镜，未保存本段，请重试。')
                    seq=len(data['pages'])+len(newpages)+1
                    panels=[]
                    for j,p in enumerate(raw['panels']):
                        if not str(p.get('prompt','')).strip():raise ValueError('某个分格提示词为空，未保存本段，请重试。')
                        ids=[aliases.get(x,x) for x in p.get('characters',[])]
                        if any(x not in known for x in ids):raise ValueError('分镜引用了未定义角色，未保存本段，请重试。')
                        panel={'id':f'p{seq:04d}-f{j+1:02d}','prompt':str(p['prompt']),'dialogue':str(p.get('dialogue','')),'characters':ids,'note':str(p.get('note',''))}
                        if settings.get('💬文字方式') in ('无字漫画','留白气泡后期加字'):panel['dialogue']=''
                        if 'bbox' in p:panel['bbox']=p['bbox']
                        if 'shape' in p:panel['shape']=str(p['shape'])
                        if 'bubble' in p:panel['bubble']=str(p['bubble'])
                        panels.append(panel)
                    locked_count=settings.get('🔢格数',0)
                    if locked_count and len(panels)!=locked_count:
                        raise ValueError(f'AI返回{len(panels)}格，但本书锁定每页{locked_count}格。本段未保存，请继续分析。')
                    newpages.append({'id':f'p{seq:04d}','index':seq,'title':str(raw.get('title',f'第{seq}页')),'summary':str(raw.get('summary','')),'prompt':'','panels':panels,'seed':(seed+seq*1009)%(2**32),'rev':0,'status':'planned','history':[],'source_segment':index+1})
                data['characters']=list(known.values());data['pages'].extend(newpages);data['chunks_done']=index+1;data.pop('pending_segment',None)
                prefix='[DAPAO_COMIC_REFERENCES_V1]'
                if comic_direction.startswith(prefix):
                    plan=json.loads(comic_direction.split('\n',1)[0][len(prefix):])
                    for binding in plan['slots']:
                        if binding['role']!='角色':continue
                        matching=next((c for c in data['characters'] if c['name']==binding['name']),None)
                        if matching is None and binding['name']=='主角' and data['characters']:matching=data['characters'][0]
                        desc=data.get('reference_inputs',{}).get('reference_'+str(binding['slot']))
                        if matching and desc and not matching.get('reference'):
                            matching['reference']=desc;matching['reference_origin']='user'
                data['continuity']=str(result.get('continuity',''));data.pop('error',None)
                if index==0 and data['title']==project_id:data['title']=str(result.get('title',data['title']))
                data.setdefault('planning_checks',[]).append({'segment':index+1,'version':3,'source_audit':settings.get('🛠️创作模式')=='忠实整理','corrections':result.get('audit_issues',[]),'layout_repairs':[{'page':i+1,'method':p['layout_repair']} for i,p in enumerate(result['pages']) if p.get('layout_repair')]})
                db.write(project_id,data)
                print(f'[连续漫画] 已分析片段 {index+1}/{len(chunks)}，累计 {len(data["pages"])} 页',flush=True)
            data['status']='ready';data['planning_stage']='done';db.write(project_id,data)
            return io.NodeOutput(project_id,f'规划完成：{len(data["pages"])}页，{len(data["characters"])}名角色。可先生成角色设定或选择本次页数。')
        except Exception as error:
            data['error']=str(error);db.write(project_id,data);raise
        finally:_release_model(active)

NODE_CLASS_MAPPINGS={'DapaoMangaPlanner':DapaoMangaPlanner}
NODE_DISPLAY_NAME_MAPPINGS={'DapaoMangaPlanner':'连续漫画·小说导演@炮老师的小课堂'}

