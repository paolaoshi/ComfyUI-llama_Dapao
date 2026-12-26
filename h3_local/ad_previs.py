"""Shot boundaries and camera-only conditioning for the dedicated product guide."""
from pathlib import Path
import re
import numpy as np
import torch
import torch.nn.functional as F

def guide_slot(text,count):
    # The router writes the role table ahead of the raw user brief.
    before,marker,_=text.partition("用户说明：")
    if not marker or "AD_SOUND_SETTINGS=" not in text:
        return 0
    m=re.search(r"(?m)^白模视频为 <Video ([1-3])>，",before)
    if not m:
        return 0
    index=int(m[1])
    if index!=count:
        raise ValueError("白模与模型输入的参考视频顺序不一致，请检查 #711、#600、#440 的视频连接。")
    return index

def boundaries(frames):
    # Work on every decoded frame in short batches; preserve the original video.
    n=len(frames)
    if n<2:
        return [0,n]
    reduced=[]
    for chunk in frames.split(12):
        thumb=F.interpolate(chunk[...,:3].detach().movedim(-1,1).float(),size=(80,80),mode="area")
        reduced.append(thumb.cpu())
    x=torch.cat(reduced,dim=0).numpy()
    step=np.abs(np.diff(x,axis=0))
    score=np.mean(step,axis=(1,2,3))*255
    candidates=[]
    for j in range(3,len(score)-3):
        around=np.r_[score[max(j-6,0):j],score[j+1:j+7]]
        threshold=max(4.0,np.median(around)*3.75+1.7)
        if score[j]>threshold and score[j]>=max(score[j-1],score[j+1]):
            candidates.append((score[j]/threshold,j+1))
    cuts=[]
    for _,frame in sorted(candidates,reverse=True):
        if min(abs(frame-k) for k in [0,n,*cuts])>=5:
            cuts.append(frame)
    return [0,*sorted(cuts),n]

def stamp(t):
    return f"{t:.2f}"

def ranges(cuts,duration):
    return [(stamp(a*duration/cuts[-1]),stamp(b*duration/cuts[-1])) for a,b in zip(cuts,cuts[1:])]


def travel(frames):
    """Estimate screen-space travel. Never infer a lens length or physical angle from flow."""
    import cv2
    if len(frames)<6:
        return ""
    h,w=frames.shape[1:3]
    ratio=256/max(h,w)
    hh,ww=max(24,round(h*ratio)),max(24,round(w*ratio))
    sample=frames[::3,...,:3]
    planes=[]
    for subset in sample.split(12):
        reduced=F.interpolate(subset.detach().movedim(-1,1).float(),size=(hh,ww),mode="area")
        planes.extend((reduced.mean(dim=1)*255).clamp(0,255).byte().cpu().numpy())
    steps=[]
    for a,b in zip(planes,planes[1:]):
        pt=cv2.goodFeaturesToTrack(a,120,.005,5,blockSize=5)
        if pt is None or len(pt)<4:continue
        q,status,e=cv2.calcOpticalFlowPyrLK(a,b,pt,None,winSize=(21,21),maxLevel=2)
        if q is None:continue
        good=(status.ravel()==1)&(e.ravel()<12)
        if good.sum()<4:continue
        P,Q=pt[good].reshape(-1,2),q[good].reshape(-1,2)
        M,mask=cv2.estimateAffinePartial2D(P,Q,ransacReprojThreshold=1.1)
        if M is None or mask.sum()<4:continue
        keep=mask.ravel()==1
        A=P[keep]
        dx,dy=np.median(Q[keep]-A,axis=0)
        scale=np.linalg.norm(M[:,0])
        if not .82<scale<1.2 or np.linalg.norm(np.ptp(A,axis=0))<.14*max(hh,ww):
            scale=1.
        steps.append((np.log(scale),dx/ww,dy/hh))
    if len(steps)<max(2,.45*(len(planes)-1)):
        return ""
    s=np.array(steps)
    total=s.sum(axis=0)
    reliable=abs(total)>.38*np.abs(s).sum(axis=0)
    facts=[]
    if reliable[0] and abs(total[0])>.215:
        facts.append("Progressively tighten framing (push in)" if total[0]>0 else "Gradually widen framing (pull back)")
    elif max(abs(total[1:]))>.24 and any(reliable[1:]):
        facts.append("Maintain similar scale during the tracking move")
    for i,axis in [(1,("left","right")),(2,("up","down"))]:
        if reliable[i] and abs(total[i])>.115:
            facts.append("tracked detail moves "+axis[int(total[i]>0)]+" on screen")
    if len(s)>=8 and np.max(np.abs(s[-max(2,len(s)//5):]))<.0015:
        facts.append("settle into a steady hold")
    return "; ".join(facts)+("." if facts else "")

def compare_proxy(llm,product,frames,params,complete,reply):
    from .media import image_grid_content,image_content
    ids=np.linspace(0,len(frames)-1,4).round().astype(int).tolist()
    task=("Compare silhouette proportions only. First image is one real product. Second is a four-frame montage of a camera proxy. "
          "Compare only fully visible upright views, ignoring the pedestal. Is the product the same basic shape and height-to-width ratio? "
          "A squat tin and a tall flask differ even though both are cylinders. Ignore color, print and material. "
          "Answer exactly DIFFERENT if body aspect differs substantially or the overall shape is different, SAME if compatible, UNKNOWN if unsure.")
    answer,_=complete(llm,[{'role':'system','content':task},
        {'role':'user','content':[image_content(product),image_grid_content(frames,ids)]}],
        {**params,'max_tokens':16,'temperature':.05})
    result=reply(answer).strip().strip("*. ").upper()
    return result if result in ("SAME","DIFFERENT") else "UNKNOWN"


def camera_only(note):
    # A reference landmark identifies a 2D location, never a new product detail.
    note=re.sub(r"\b(?:small |tiny |raised |engraved |embossed |printed |centered |white |gray |grey |black |dark )*(?:triangle|triangular|star|circular|square|diamond|round|geometric|cross|oval|rectangular|heart)(?:[- ]shaped)?\s+(?:mark(?:ing)?|icon|label|symbol|feature|logo|emblem|detail|motif|badge|design|pattern|stamp|engraving)\b","surface detail",note,flags=re.I)
    note=re.sub(r"\b(?:triangle|logo|emblem|branding|inscription|watermark|symbol|badge|lettering|printed text|label)\b","surface detail",note,flags=re.I)
    note=re.sub(r"\b(?:tall |slim |slender |cylindrical |white |gray |grey |plain |matte )*(?:bottle|tumbler|flask|canister|cylinder|vessel|mug|cup|container)\b","product",note,flags=re.I)
    return re.sub(r"\b(?:ribbed |ridged |knurled |screw[- ]on )?(?:cap|lid)\b","upper part",note,flags=re.I)


def plan_guide(llm,frames,index,duration,params,complete,reply):
    from .media import image_grid_content,text_content
    cuts=boundaries(frames)
    times=ranges(cuts,duration)
    skill=Path(__file__).with_name("custom_skills")/"h3-product-commercial"/"guide-camera"/"SKILL.md"
    observations=[]
    moves=[travel(frames[a:b]) for a,b in zip(cuts,cuts[1:])]
    for offset in range(0,len(times),8):
        visual=[]
        for i in range(offset,min(offset+8,len(times))):
            start,end=cuts[i:i+2]
            sample=[start,start+(end-start-1)//3,start+2*(end-start-1)//3,end-1]
            visual.extend([text_content(f"SHOT {i+1}: four successive views in reading order. No cuts inside. Verified optical tracking overrides ambiguous views: {moves[i]}. Describe subject and angle consistently with these measurements."),image_grid_content(frames,sample)])
        messages=[{"role":"system","content":skill.read_text(encoding="utf8")},{"role":"user","content":visual}]
        response,_=complete(llm,messages,{**params,"temperature":.12,"max_tokens":1400})
        result=reply(response)
        for j in range(offset,min(offset+8,len(times))):
            m=re.search(rf"(?im)^\s*[*# ]*SHOT\s*{j+1}\s*[:：|.-]\s*([^ \n].*)$",result)
            val=m[1].strip(" *") if m else ""
            if not val or re.search(r'[<>\u4e00-\u9fff]',val):
                val=f"Match shot {j+1} of the guide exactly in angle, scale, camera path, framing and settling motion."
            motion=moves[j]
            # Prefer measured direction over a conflicting visual description.
            if motion:
                bad=None
                if "push in" in motion:bad=r"pull[s ing-]*back|pulls? away|zoom[s ing-]*out|widens?|wider|widening|dolly out|moves? away"
                elif "pull back" in motion:bad=r"push[es ing-]*in\b|closer|zoom[s ing-]*in\b|tighten|dolly in"
                elif "similar scale" in motion:bad=r"zoom|push(es|ing)? in|pull(s|ing)? back|widens|tighten"
                if bad:
                    val=" ".join(t for t in re.split(r"(?<=[.!?])\s+",val) if not re.search(bad,t,re.I))
                val=motion+" "+val
            observations.append(camera_only(val[:500].strip()))
    return dict(index=index,cuts=cuts,times=times,notes=observations,source_seconds=len(frames)/24)

def guide_instruction(g):
    rows="\n".join(f"SHOT {i+1}: {hint}" for i,hint in enumerate(g['notes']))
    vid=g['index']
    return (f"专用白模已连接 <Video {vid}>。用户未提白模也必须执行，优先于通用3到4镜建议。"
            f"按下列{len(g['times'])}镜顺序，不合并、不添镜。只用白模的机位、角度、透视、运动、主体尺寸、物体动作和时序。"
            "如普通参考冲突，以本表为准。产品外观、材质和真实标志以主图为准。白模不提供材质、布景或声音。"
            "retention_analysis 明确视频号和参考职责。detailed_description 严格每镜一行，"
            "机位运镜由程序添加，必须只写环境和画面内的人物、物体、光影与动作，不得复述白模的装饰、墙、台座或背景。"
            "白模负责机位与动作。用户没指定操作且图中商品没动就维持开合与位置，不加开口、冒汽、变形和人为使用，不编内容物、温度和功效。每镜行动全段约15个英文单词，专写光线与实物变化。各镜必须补充用户要的环境和光线、主体原本真实材质、场景连续性，不要复制灰色墙体或代理背景。"
            "以 SHOT 1:、SHOT 2: 等开头，不写时间数字（会自动插入实测时间），写画面内的动作、光线与同步拟音，"
            "不得另写时间轴或额外换景，避免重复描述摄影机，尊重用户明确的镜头限制。场景和人物要求跟随同一机位。"
            "镜头内起止姿态连贯，不用等间隔替代切点。对白在原镜头内完成。\n"+rows)

def shot_parts(text):
    return re.split(r"(?im)^\s*\**detailed_description\**\s*[:：]\s*",text,maxsplit=1)

def creative_lines(text):
    parts=shot_parts(text)
    if len(parts)!=2:
        return [],"",""
    tail=re.split(r"(?im)^\s*\**overall_soundscape\**\s*[:：]\s*",parts[1],maxsplit=1)
    if len(tail)!=2:
        return [],"",""
    a=re.split(r"(?im)^\s*[*# ]*SHOT\s*\d+\s*[:：|.-]\s*\**",tail[0])[1:]
    return [s.strip() for s in a],parts[0],tail[1]

def guide_issues(text,g):
    items,_,_=creative_lines(text)
    if len(items)!=len(g["times"]) or not all(items):
        return [f"Write exactly {len(g['times'])} shots in detailed_description, named SHOT 1:, SHOT 2:, etc. Start each label on a new line, no timestamps. Then overall_soundscape: on its own line."]
    return []

def finish_guide(text,g):
    if guide_issues(text,g):
        raise ValueError("白模镜头数量与导演分镜不符，已停止以免丢镜。请简化文案或分段上传。")
    lines,head,tail=creative_lines(text)
    slot=g['index']
    track=(f"<Video {slot}> is a silent camera and blocking guide only. Match all {len(g['times'])-1} cuts on time, view angles, "
           "perspective, subject scale, motion direction and timing. Keep the real product appearance from <Picture 1>. "
           "Discard proxy colors and scenery. Keep each movement inside its shot. No dissolves or interpolation across cuts.")
    if g.get("fit")=="DIFFERENT":
        track+=" Preserve the exact width relative to height and outline from <Picture 1> throughout. Reframe around its actual silhouette. Match only the camera path and edit points. Track existing features. Do not transfer any markings from the guide."
    timed=[]
    # Keep shot-specific acting, lighting, and object changes; avoid asking for a camera move twice.
    def unique_action(hint,action):
        def words(s):
            return {w[:5] for w in re.findall("[a-z]{4,}",s.lower()) if w not in ("with","that","from","into","this","while","then","when","they","each","shot","camera")}
        known=words(hint)
        keep=[]
        for sentence in re.split(r"(?<=[.!?])\s+",action):
            tokens=words(sentence)
            if "<d>" not in sentence and len(tokens)>3 and len(tokens & known)/len(tokens)>.55:
                continue
            keep.append(sentence)
        return " ".join(keep)
    for (a,b),hint,action in zip(g['times'],g['notes'],lines):
        action=re.sub(r"^\s*(?:\d+:)?\d+(?:\.\d+)?s?\s*[-–—]\s*(?:\d+:)?\d+(?:\.\d+)?s?\s*[:：]?\s*","",action)
        action=unique_action(hint,action)
        if "<d>" not in action:
            action=" ".join(q for q in re.split(r"(?<=[.!?])\s+",action) if not re.search(r"\bcamera\b|\b(?:push|pull|zoom|tilt|pan|track|dolly)(?:es|s|ing)? (?:back|in|down|out|up|across|toward)\b",q,re.I))
        if "similar scale" in hint:
            hint+=" Stay at this same magnification until the cut. No early pullback."
        entry="Hard cut. " if timed else ""
        if len(timed)+1<len(g['times']):
            action+=f" Hold this shot until {b}s."
        timed.append(f"{a}s-{b}s: {entry}{hint} {action}".strip())
    stamp_cn="白模视频"+str(slot)+" · "+str(len(timed))+"镜 · "+" / ".join(a+"–"+b+"秒" for a,b in g['times'])
    stamp_cn+={"DIFFERENT":" · 白模轮廓不符，优先商品比例","SAME":" · 白模轮廓相近","UNKNOWN":" · 轮廓未判定"}.get(g.get('fit'),"")
    head=re.sub(r"(?im)^(intent_cn\s*[:：][^\n]*)",lambda m:m[1]+"  "+stamp_cn,head,count=1)
    return head.rstrip()+"\n"+track+"\n\ndetailed_description:\n"+"\n".join(timed)+"\n\noverall_soundscape:\n"+tail.strip()
