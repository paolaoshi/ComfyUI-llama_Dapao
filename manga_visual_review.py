"""Visual page QA using the existing local multimodal runtime and internal Skill."""
import json,time,hashlib
import torch.nn.functional as F
from pathlib import Path
from .h3_local_prompt_node import _reply,_sampling_settings
from .multi_turn_chat_node import _create_completion,_model_settings
from .h3_local.media import image_content,text_content

SKILL=Path(__file__).parent/'skills'/'manga-page-review'/'SKILL.md'

def review_page(db,llm,model,key,index,decode_json):
    data=db.store(key)
    if not data or not 0<=index<len(data.get('pages',[])):raise ValueError('校稿页码不存在')
    page=data['pages'][index]
    if not page.get('output') or page.get('rendered_rev')!=page.get('rev',0):raise ValueError('请先生成当前版本页面，再进行成图校稿')
    stamp=db.review_stamp(data,page);options=_model_settings(model)
    if options['mmproj_file'] in ('None','无',''):raise ValueError('成图校稿需要匹配的视觉投影mmproj')
    present={c for p in page['panels'] for c in p.get('characters',[])}
    cast=[{k:c.get(k) for k in ('id','name','appearance','source_facts')} for c in data['characters'] if c['id'] in present]
    payload={'page_number':index+1,'page':{k:page.get(k) for k in ('title','summary','panels')},'characters':cast,
        'book_settings':data.get('comic_settings',{}),'fixed_assets':db.page_assets(data,page),
        'previous_story':[{'page':p['index'],'summary':p['summary'],'panels':[{'note':x.get('note',''),'dialogue':x.get('dialogue','')} for x in p['panels']]} for p in data['pages'][max(0,index-3):index]],
        'instruction':'仅评价第一张当前页实际画面。其余图用于有明确标签的对照。不要根据分镜臆测成图问题。'}
    content=[text_content(json.dumps(payload,ensure_ascii=False)),text_content('图片1：当前待检漫画页；只有此图中的问题写入issues。'),image_content(db.load_reference(page['output']))]
    images=[{'role':'current','page':index+1,'output':page['output']}]
    if index and data['pages'][index-1].get('output') and data['pages'][index-1].get('rendered_rev')==data['pages'][index-1]['rev']:
        prev=data['pages'][index-1];content.extend([text_content('对照图片：前一页。只用于确认此前已发生状态，不要求当前页重复相同动作。'),image_content(db.load_reference(prev['output']))]);images.append({'role':'previous','page':index,'output':prev['output']})
    for c in [c for c in data['characters'] if c['id'] in present and c.get('reference')][:3]:
        content.extend([text_content('角色外貌参考：'+c['name']+'。只比较此人物固定特征，不复制姿态、场景或排版。'),image_content(db.load_reference(c['reference']))]);images.append({'role':'character','name':c['name'],'output':c['reference']})
    current=db.load_reference(page['output']);h,w=current.shape[1:3]
    image_sha=hashlib.sha256(db.image_path(page['output']).read_bytes()).hexdigest()
    mapping=page.get('region_map',{})
    calibrated=mapping.get('boxes',{}) if mapping.get('image_sha256')==image_sha else {}
    for pi,panel in enumerate(page['panels'][:4]):
        box=calibrated.get(panel['id'],panel.get('bbox'))
        if not box or len(box)!=4:continue
        x1,y1,x2,y2=box;crop=current[:,max(0,int(y1*h)):min(h,int(y2*h)),max(0,int(x1*w)):min(w,int(x2*w)),:]
        ch,cw=crop.shape[1:3]
        if min(ch,cw)<8:continue
        scale=min(1,640/max(ch,cw))
        crop=F.interpolate(crop.permute(0,3,1,2),size=(max(1,round(ch*scale)),max(1,round(cw*scale))),mode='bilinear',align_corners=False).permute(0,2,3,1)
        content.extend([text_content(f'当前页第{pi+1}格区域放大（优先使用当前成图已校准区域）：只用于看清文字、手部、服装等细节，不是新页面或额外分格。实际格线可能偏移，位置归属仍以第一张整页为准。'),image_content(crop)])
        images.append({'role':'current_detail','panel':pi+1,'box':box,'long_edge':max(crop.shape[1:3])})
    messages=[{'role':'system','content':SKILL.read_text('utf-8')},{'role':'user','content':content}]
    started=time.time()
    for attempt in range(2):
        response,_=_create_completion(llm,messages,{**_sampling_settings(options['think']),'seed':page['seed'],'temperature':0.05,'max_tokens':3500,'stream':False})
        raw=_reply(response)
        try:result=db.validate_review(decode_json(raw),len(page['panels']));break
        except ValueError as error:
            if attempt:raise ValueError('成图校稿返回格式无效；图片已保留，可以重新检查。'+str(error))
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'修正完整JSON格式：'+str(error)+'。必须含summary、issues列表和uncertain_checks列表。保留实际观察，不编造图像内容。'}])
    result.update(duration_seconds=round(time.time()-started,2),model=options.get('model_file','existing local model'),compared_images=images,image_sha256=image_sha,skill='manga-page-review')
    db.commit_ai_review(key,index,stamp,result)
    return result
