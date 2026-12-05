import { api } from '../../scripts/api.js';
import { app } from '../../scripts/app.js';
import { createMangaProgress } from './manga_progress.js';
export const DEFAULT_REGION_REFINE = "请润色当前区域已有画面提示词，使镜头、动作、人物关系与场景表达更清晰且适合绘制。遵守整本已锁定的画风、角色外观和参考用途，保留本区域剧情含义、人物、对白、分格边界与气泡设置；不添加新角色、新事件或额外分格，不改其他区域。";
// Visual per-panel editing. Reuses the existing cloud project, revisions and jobs.
export function openRegionEditor({project,index,request,start,onChanged,imageUrl}){
 const clone=x=>structuredClone(x),el=(tag,attrs={},...children)=>{const n=document.createElement(tag);for(const [k,v] of Object.entries(attrs)){if(k.startsWith('on'))n[k]=v;else if(k==='text')n.textContent=v;else if(k==='class')n.className=v;else if(k==='style')n.style.cssText=v;else if(k in n)n[k]=v;else n.setAttribute(k,v);}n.append(...children);return n;};
 const field=(label,node,parent)=>{node.setAttribute('aria-label',label);parent.append(el('label',{class:'dve-field'},el('span',{text:label}),node));return node;};
 let data=clone(project),page=clone(data.pages[index]),draft=clone(page.panels),selected=0,dirty=false,busy=false,closed=false,mode='select',drag=null,patchBox=null,polygonPoints=[],patchPolygon=null,alpha=.13,show=true,zoom=1;
 function currentMap(){const m=page.region_map;return draft.map(p=>[...((m?.image_sha256===page.current_image_sha256&&m?.boxes?.[p.id])||p.bbox||[0,0,1,1])]);}
 let mapDraft=currentMap(),baselineMap=clone(mapDraft),dirtyMap=false;
 const viewBox=i=>mode==='layout'?(draft[i].bbox||[0,0,1,1]):mapDraft[i]||draft[i].bbox||[0,0,1,1];
 const undo=[],redo=[],aiDrafts={},repairDrafts={};let timer,pendingAction=null;
 const previousFocus=document.activeElement,layer=el('div',{class:'dm-shade dve',role:'dialog','aria-modal':'true','aria-label':'可视化分区编辑'}),shell=el('section',{class:'dm-shell dve-shell'});
 const css=el('style',{text:`.dve{z-index:10030!important}.dve:not([data-mode="polygon"]) .dve-poly-action{display:none}.dve-shell{width:98vw!important;max-width:1700px;height:95vh!important;display:flex;flex-direction:column}.dve-bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:12px 18px;border-bottom:1px solid #35475e}.dve-bar>select{width:auto!important;max-width:350px!important;flex:0 1 auto}.dve-bar>strong{font-size:16px}.dve-status{padding:8px 18px;white-space:pre-wrap;background:#123039;min-height:36px}.dve-body{display:grid;grid-template-columns:minmax(320px,1fr) minmax(320px,410px);min-height:0;flex:1}.dve-stage{overflow:auto;background:#0d141f;padding:20px;min-width:0}.dve-paper{position:relative;background:#fff;margin:auto;max-width:100%;width:600px;touch-action:none;isolation:isolate}.dve-paper>img{display:block;width:100%;height:auto;pointer-events:none}.dve-paper.blank{aspect-ratio:2/3}.dve-box{position:absolute!important;border:2px solid var(--dve-color)!important;border-radius:0!important;min-height:0!important;padding:0!important;background:color-mix(in srgb,var(--dve-color) calc(var(--dve-alpha)*100%),transparent)!important;color:#fff!important;overflow:visible;text-align:left;box-shadow:none!important}.dve-box.selected{border-width:3px!important;z-index:3}.dve-tag{position:absolute;top:0;left:0;max-width:100%;background:#132437ed;padding:4px 7px;font-size:13px;line-height:1.4;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;pointer-events:none}.dve-handle{position:absolute;width:12px;height:12px;background:#fff;border:2px solid #00a7a0;border-radius:2px;z-index:4;transform:translate(-50%,-50%)}.dve-inspector{overflow:auto;padding:16px;border-left:1px solid #35475e;min-width:0}.dve-field{display:flex;flex-direction:column;gap:5px;margin:10px 0}.dve-field>span{font-size:13px;color:#becddd}.dve textarea{width:100%;resize:vertical;min-height:80px;box-sizing:border-box}.dve input,.dve select{max-width:100%;box-sizing:border-box}.dve-inspector h3{margin:0 0 12px}.dve-inspector .dve-prompt{min-height:140px;height:150px}.dve-ai-options{margin:8px 0}.dve-positions{display:grid;grid-template-columns:1fr 1fr;gap:5px}.dve-positions input{width:100%}.dve-actions{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.dve-repair-box{position:absolute;border:3px dashed #ffc95d;pointer-events:none;z-index:5}.dve-muted{font-size:12px;color:#a9bbcc;line-height:1.6}.dve-paper.layout .dve-box,.dve-paper.calibrate .dve-box{cursor:move}.dve-paper.repair{cursor:crosshair}.dve-bottom{padding:10px 18px;border-top:1px solid #35475e;display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap}@media(max-width:780px){.dve-body{grid-template-columns:1fr;overflow:auto;display:block}.dve-stage{height:48vh;max-height:50vh}.dve-inspector{overflow:visible;border-left:0}.dve-shell{height:98vh!important}.dve-bar{padding:8px}.dve-paper{width:330px}}`});
 const progress=createMangaProgress(api,app,el);
 const status=el('div',{class:'dve-status',role:'status'}),stage=el('div',{class:'dve-stage'}),paper=el('div',{class:'dve-paper'}),inspector=el('div',{class:'dve-inspector'}),controls=el('div',{class:'dve-bar'}),body=el('div',{class:'dve-body'},stage,inspector);
 function say(message,error=false){status.textContent=message;status.style.background=error?'#4b2629':'#123039';}
 const safe=f=>async()=>{try{await f();}catch(e){say(e.message||String(e),true);}};
 const close=()=>{if((dirty||dirtyMap)&&!confirm('当前分区修改尚未保存，关闭会放弃这些修改。继续关闭？'))return;closed=true;progress.dispose();clearTimeout(timer);resizeObserver.disconnect();layer.remove();previousFocus?.focus();};
 const title=el('strong',{text:`可视化分区编辑 · 第 ${index+1} 页 · ${page.title}`});
 const closeButton=el('button',{text:'关闭编辑',onclick:close});
 const modeSelect=el('select',{'aria-label':'画布操作模式',onchange:()=>{mode=modeSelect.value;if(mode==='calibrate'&&!page.output){mode=modeSelect.value='select';say('先生成漫画页，才能校准成图区域。',true);return;}patchBox=null;polygonPoints=[];patchPolygon=null;drawCanvas();drawInspector();say(mode==='calibrate'?'拖动或缩放彩色框，使其贴合当前成图。保存校准不会改提示词或重绘图片。':mode==='layout'?'拖动区域移动位置，拖动白色手柄调整大小。保存后需整页重绘。':mode==='polygon'?'沿实际格线依次点击顶点，至少3点后点击“闭合圈选”。适合斜切格与不规则区域。':mode==='repair'?'在成图上拖出修图范围，再填写右侧“选区修改要求”。':'点击画面上的区域，在右侧编辑提示词。');}},...[["select","点选区域"],["layout","调整下次出图布局"],["calibrate","校准当前成图区域"],["repair","框选局部修图"],["polygon","多边形精确圈选"]].map(([value,text])=>el('option',{value,text})));
 const panelSelect=el('select',{'aria-label':'当前区域',onchange:()=>{select(Number(panelSelect.value));revealSelected();}});
 const undoButton=el('button',{text:'撤销',onclick:()=>travel(undo,redo)}),redoButton=el('button',{text:'重做',onclick:()=>travel(redo,undo)});
 const saveButton=el('button',{class:'dm-primary',text:'保存分区',onclick:safe(save)});
 const renderButton=el('button',{text:'整页生成 / 重绘',onclick:safe(()=>run({operation:'generate',kind:'漫画页',mode:'range',start:index+1,count:1,rerender:true}))});
 controls.append(title,el('span',{style:'flex:1'}),saveButton,renderButton,closeButton);
 const tools=el('div',{class:'dve-bar'},modeSelect,panelSelect,undoButton,redoButton,el('button',{text:'新增区域',onclick:()=>{if(busy)return;if(draft.length>=100){say('一页最多100个区域。',true);return;}checkpoint();draft.push({id:page.id+'-custom-'+Date.now(),prompt:'',note:'新增区域',dialogue:'',characters:[],bbox:[.12,.12,.62,.42],shape:'按整本分格风格',bubble:'无气泡'});selected=draft.length-1;mapDraft.push([...draft[selected].bbox]);dirtyMap=true;dirty=true;patchBox=null;polygonPoints=[];patchPolygon=null;draw();say('已新增区域：填写右侧画面提示词，再拖动调整位置。');}}));
 tools.append(el('label',{class:'dve-muted'},el('input',{type:'checkbox',checked:true,onchange:e=>{show=e.target.checked;drawCanvas();}}),'显示区域'),el('input',{type:'range',min:0,max:.45,step:.01,value:alpha,'aria-label':'区域底色透明度',style:'width:100px',oninput:e=>{alpha=Number(e.target.value);drawCanvas();}}));
 tools.append(el('button',{class:'dve-poly-action',text:'撤回上一点',onclick:()=>{if(busy)return;polygonPoints.pop();patchPolygon=null;patchBox=null;drawCanvas();drawInspector();say('已撤回一个顶点，可继续圈选。');}}),el('button',{class:'dve-poly-action',text:'闭合圈选',onclick:()=>{if(!busy)finishPolygon();}}),el('button',{class:'dve-poly-action',text:'清除圈选',onclick:()=>{if(busy)return;polygonPoints=[];patchPolygon=null;patchBox=null;drawCanvas();drawInspector();say('临时圈选已清除，原图和提示词保持不变。');}}));
 const zoomSelect=el('select',{'aria-label':'画布缩放',onchange:()=>{zoom=zoomSelect.value==='width'?'width':Number(zoomSelect.value);drawCanvas();revealSelected();}},...[['1','整页适应'],['width','适应宽度（上下滚动）'],['1.5','放大 150%'],['2','放大 200%']].map(([value,text])=>el('option',{value,text})));tools.append(zoomSelect);
 stage.append(paper);shell.append(controls,progress.root,tools,status,body,el('div',{class:'dve-bottom'},el('span',{class:'dve-muted',text:'区域框表示规划范围，可按成图校准。斜切、破框等实际格线仍由原漫画风格控制。'})));layer.append(css,shell);document.body.append(layer);
 function checkpoint(){const snapshot=JSON.stringify({panels:draft,map:mapDraft});if(undo.at(-1)!==snapshot)undo.push(snapshot);if(undo.length>60)undo.shift();redo.length=0;updateButtons();}
 function travel(from,to){if(busy||!from.length)return;to.push(JSON.stringify({panels:draft,map:mapDraft}));const snapshot=JSON.parse(from.pop());draft=snapshot.panels;mapDraft=snapshot.map;selected=Math.min(selected,draft.length-1);dirty=JSON.stringify(draft)!==JSON.stringify(page.panels);dirtyMap=JSON.stringify(mapDraft)!==JSON.stringify(baselineMap);patchBox=null;polygonPoints=[];patchPolygon=null;draw();say('已撤销 / 重做草稿，保存后才应用到作品。');}
 function updateButtons(){undoButton.disabled=busy||!undo.length;redoButton.disabled=busy||!redo.length;saveButton.disabled=busy||!(dirty||dirtyMap);saveButton.textContent=mode==='calibrate'?'保存成图区域':'保存分区';renderButton.disabled=busy;modeSelect.disabled=busy;panelSelect.disabled=busy;tools.querySelectorAll('button,input').forEach(n=>{if(n!==undoButton&&n!==redoButton)n.disabled=busy;});inspector.inert=busy;paper.style.pointerEvents=busy?'none':'';}
 function changed(){dirty=true;updateButtons();}
 function imageReady(){const im=paper.querySelector('img');return !!(im?.complete&&im.naturalWidth>0);}
 async function exactEdit(endpoint,payload,notice){
  if(!imageReady())throw Error('成图预览尚未加载完成，请等待或重新打开编辑器。');
  busy=true;updateButtons();
  try{const result=await request(endpoint,payload);data=result.project;page=clone(data.pages[index]);draft=clone(page.panels);mapDraft=currentMap();baselineMap=clone(mapDraft);dirtyMap=false;onChanged(data);draw();say(notice);}
  finally{busy=false;updateButtons();}
 }
 function select(i){selected=i;patchBox=null;polygonPoints=[];patchPolygon=null;drawCanvas();drawInspector();panelSelect.value=String(i);say(`正在编辑第 ${i+1} 区：提示词、对白与AI润色只关联这一区域。`);}
 function revealSelected(){if(zoom!=='width')return;const r=paper.getBoundingClientRect(),s=stage.getBoundingClientRect();stage.scrollTop+=r.top+viewBox(selected)[1]*r.height-s.top-20;}
 function rect(n,b){n.style.left=b[0]*100+'%';n.style.top=b[1]*100+'%';n.style.width=(b[2]-b[0])*100+'%';n.style.height=(b[3]-b[1])*100+'%';}
 function drawCanvas(){
  layer.dataset.mode=mode;paper.replaceChildren();paper.className='dve-paper '+(page.output?'':'blank ')+mode;
  const rs=data.render_settings||{},ticket=page.history?.at(-1)?.ticket;const w=ticket?.width||rs['自定宽度']||1280,h=ticket?.height||rs['自定高度']||1920;
  paper.style.aspectRatio=`${w}/${h}`;paper.style.width=Math.max(120,zoom==='width'?stage.clientWidth-40:Math.min(stage.clientWidth-40,(stage.clientHeight-40)*w/h,700)*zoom)+'px';
  if(page.output){const im=el('img',{src:imageUrl(page.output),alt:`第${index+1}页漫画`,onerror:()=>say('成图预览加载失败，请关闭并重新打开编辑器；不会重新生成。',true)});paper.append(im);}
  if(show)draft.forEach((p,i)=>{
   const b=viewBox(i),node=el('button',{type:'button',class:'dve-box'+(i===selected?' selected':''),'aria-label':`编辑区域 ${i+1}`,'aria-pressed':String(i===selected),style:`--dve-color:hsl(${(i*67+170)%360} 75% 60%);--dve-alpha:${alpha}`});rect(node,b);
   node.append(el('span',{class:'dve-tag',text:`${i+1} · ${(p.note||p.prompt||'待填写内容').slice(0,30)}`}));
   node.onclick=e=>{e.stopPropagation();if(mode==='select')select(i);};node.onpointerdown=e=>{if(!['layout','calibrate'].includes(mode)||busy)return;if(mode==='calibrate'&&!imageReady()){say('成图预览尚未加载完成，暂不能校准。',true);return;}e.preventDefault();e.stopPropagation();selected=i;panelSelect.value=String(i);checkpoint();drag={kind:'move',start:point(e),origin:[...b],i};node.setPointerCapture(e.pointerId);drawInspector();};
   if(i===selected&&['layout','calibrate'].includes(mode))for(const [name,x,y] of [['nw',0,0],['n',.5,0],['ne',1,0],['e',1,.5],['se',1,1],['s',.5,1],['sw',0,1],['w',0,.5]]){
    const handle=el('span',{class:'dve-handle','data-handle':name,style:`left:${x*100}%;top:${y*100}%;cursor:${name}-resize`});
    handle.onpointerdown=e=>{if(mode==='calibrate'&&!imageReady()){say('成图预览尚未加载完成，暂不能校准。',true);return;}e.preventDefault();e.stopPropagation();checkpoint();drag={kind:name,start:point(e),origin:[...b],i};node.setPointerCapture(e.pointerId);};node.append(handle);
   }
   paper.append(node);
  });
  if(patchBox&&!patchPolygon){const patch=el('div',{class:'dve-repair-box'});rect(patch,patchBox);paper.append(patch);}
  drawPolygon();
 }
 function drawPolygon(){
  if(!polygonPoints.length)return;
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 1000 1000');svg.setAttribute('preserveAspectRatio','none');svg.setAttribute('aria-label',patchPolygon?'已闭合多边形选区':'正在绘制多边形');svg.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:6';
  const line=document.createElementNS(svg.namespaceURI,patchPolygon?'polygon':'polyline');line.setAttribute('points',polygonPoints.map(([x,y])=>`${x*1000},${y*1000}`).join(' '));line.setAttribute('fill',patchPolygon?'#ffd06026':'none');line.setAttribute('stroke','#ffd060');line.setAttribute('stroke-width','3');line.setAttribute('vector-effect','non-scaling-stroke');svg.append(line);
  for(const [x,y] of polygonPoints){const c=document.createElementNS(svg.namespaceURI,'circle');c.setAttribute('cx',x*1000);c.setAttribute('cy',y*1000);c.setAttribute('r','7');c.setAttribute('fill','#fff4b8');svg.append(c);}paper.append(svg);
 }
 function finishPolygon(){
  if(polygonPoints.length<3){say('至少沿区域边缘点击3个顶点，再闭合圈选。',true);return;}
  const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]),on=(a,b,c)=>Math.abs(cross(a,b,c))<1e-10&&c[0]>=Math.min(a[0],b[0])-1e-10&&c[0]<=Math.max(a[0],b[0])+1e-10&&c[1]>=Math.min(a[1],b[1])-1e-10&&c[1]<=Math.max(a[1],b[1])+1e-10,n=polygonPoints.length;
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){if(j===i+1||(i===0&&j===n-1))continue;const a=polygonPoints[i],b=polygonPoints[(i+1)%n],c=polygonPoints[j],d=polygonPoints[(j+1)%n];if((cross(a,b,c)*cross(a,b,d)<0&&cross(c,d,a)*cross(c,d,b)<0)||on(a,b,c)||on(a,b,d)||on(c,d,a)||on(c,d,b)){say('边线发生交叉，请撤回上一点或清除后沿区域边缘依次点击。',true);return;}}
  const area=Math.abs(polygonPoints.reduce((sum,p,i)=>{const q=polygonPoints[(i+1)%n];return sum+p[0]*q[1]-q[0]*p[1];},0))/2;
  if(area<.00001){say('圈选面积过小，请重新圈选。',true);return;}
  patchPolygon=clone(polygonPoints);patchBox=[Math.min(...patchPolygon.map(p=>p[0])),Math.min(...patchPolygon.map(p=>p[1])),Math.max(...patchPolygon.map(p=>p[0])),Math.max(...patchPolygon.map(p=>p[1]))];
  drawCanvas();drawInspector();say('多边形已闭合。填写选区修改要求后点击“只重绘所选区域”；多边形之外保留原图。');
 }
 function point(e){const r=paper.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))];}
 paper.onpointerdown=e=>{if(busy)return;if(['polygon','repair'].includes(mode)&&!imageReady()){say('成图预览尚未加载完成，暂不能框选。',true);return;}if(mode==='polygon'){if(!page.output){say('先生成漫画页，才能圈选成图。',true);return;}e.preventDefault();if(patchPolygon){polygonPoints=[];patchPolygon=null;patchBox=null;}const q=point(e).map(v=>Math.round(v*10000)/10000);if(polygonPoints.length>=64){say('最多64个顶点，请闭合或清除后重新圈选。',true);return;}if(polygonPoints.some(p=>Math.hypot(p[0]-q[0],p[1]-q[1])<.002))return;polygonPoints.push(q);drawCanvas();say(`已圈选${polygonPoints.length}个顶点，沿边继续点击，完成后点击“闭合圈选”。`);return;}if(mode!=='repair')return;if(!page.output){say('先生成漫画页，才能框选成图修图。',true);return;}e.preventDefault();drag={kind:'repair',start:point(e)};paper.setPointerCapture(e.pointerId);};
 paper.onpointermove=e=>{
  if(!drag)return;const p=point(e),dx=p[0]-drag.start[0],dy=p[1]-drag.start[1];
  if(drag.kind==='repair'){patchBox=[Math.min(p[0],drag.start[0]),Math.min(p[1],drag.start[1]),Math.max(p[0],drag.start[0]),Math.max(p[1],drag.start[1])];let n=paper.querySelector('.dve-repair-box');if(!n){n=el('div',{class:'dve-repair-box'});paper.append(n);}rect(n,patchBox);return;}
  let b=[...drag.origin];if(drag.kind==='move'){const x=Math.max(-b[0],Math.min(1-b[2],dx)),y=Math.max(-b[1],Math.min(1-b[3],dy));b=[b[0]+x,b[1]+y,b[2]+x,b[3]+y];}
  else{if(drag.kind.includes('w'))b[0]=Math.max(0,Math.min(b[2]-.025,b[0]+dx));if(drag.kind.includes('e'))b[2]=Math.min(1,Math.max(b[0]+.025,b[2]+dx));if(drag.kind.includes('n'))b[1]=Math.max(0,Math.min(b[3]-.025,b[1]+dy));if(drag.kind.includes('s'))b[3]=Math.min(1,Math.max(b[1]+.025,b[3]+dy));}
  b=b.map(v=>Math.round(v*10000)/10000);if(mode==='calibrate'){mapDraft[drag.i]=b;dirtyMap=true;updateButtons();}else{draft[drag.i].bbox=b;changed();}rect(paper.querySelectorAll('.dve-box')[drag.i],b);
 };
 paper.onpointerup=()=>{if(!drag)return;const repair=drag.kind==='repair';drag=null;drawCanvas();drawInspector();say(repair?'已框选黄色修图范围；在右侧填写选区修改要求，再只重绘所选区域。':mode==='calibrate'?'成图选区已校准，保存不会重画图片。':'区域布局已调整，保存后整页重绘即可应用。');};paper.onpointercancel=()=>{drag=null;drawCanvas();};
 function input(label,value,oninput,parent=inspector,attrs={}){const n=field(label,el('textarea',{value,...attrs}),parent);n.onfocus=checkpoint;n.oninput=()=>{oninput(n.value);changed();};return n;}
 function drawInspector(){
  inspector.replaceChildren();const p=draft[selected];if(!p)return;
  inspector.append(el('h3',{text:`第 ${selected+1} 区 · 画面与提示词`}));
  input('区域说明（显示在画布上）',p.note||'',v=>{p.note=v;const tag=paper.querySelectorAll('.dve-tag')[selected];if(tag)tag.textContent=`${selected+1} · ${v.slice(0,30)}`;},inspector,{style:'min-height:50px;height:52px'});
  input('这一区域画什么',p.prompt||'',v=>p.prompt=v,inspector,{class:'dve-prompt',placeholder:'描述这一区域的人物、动作、场景和镜头，也可以直接用中文输入。'});
  inspector.append(el('div',{class:'dve-muted',text:'可直接用中文写画面要求；AI会结合整本风格整理表达。'}));
  const aiOptions=el('details',{class:'dve-ai-options'},el('summary',{text:'添加润色要求（可选）'}));inspector.append(aiOptions);
  const ai=field('AI 润色要求（可选）',el('textarea',{value:aiDrafts[p.id]||'',placeholder:'可留空直接润色；也可填写：改成惊喜表情的近景，保留人物和对白。',oninput:e=>aiDrafts[p.id]=e.target.value}),aiOptions);
  inspector.append(el('button',{class:'dm-primary',text:'AI 润色当前区域',onclick:safe(async()=>{if(!p.prompt?.trim())throw Error('请先填写这一区域画什么，再使用AI润色。');await run({operation:'refine',page:index+1,panel:selected+1,instruction:(ai.value.trim()||DEFAULT_REGION_REFINE)+' 请用简体中文输出画面提示词，保留对白原文。'});})}));
  inspector.append(el('button',{text:'转为中文',onclick:safe(()=>run({operation:'refine',page:index+1,panel:selected+1,instruction:'将当前区域的画面提示词完整、忠实地翻译为简体中文，保留所有人物、动作、场景、镜头与画风细节；不扩写，不改对白、布局或其他区域。'}))}));
  input('这一区域的对白',p.dialogue||'',v=>p.dialogue=v,inspector,{style:'min-height:60px'});
  const cast=el('div',{class:'dve-actions'});for(const c of data.characters){const n=el('input',{type:'checkbox',checked:p.characters?.includes(c.id),onchange:()=>{checkpoint();p.characters=n.checked?[...new Set([...(p.characters||[]),c.id])]:(p.characters||[]).filter(x=>x!==c.id);changed();}});cast.append(el('label',{},n,c.name));}inspector.append(el('div',{class:'dve-muted',text:'这一区域出现的角色'}),cast);
  const advanced=el('details',{},el('summary',{text:'边框、气泡和精确位置'}));inspector.append(advanced);
  input('区域边框 / 特殊样式',p.shape||'',v=>p.shape=v,advanced,{style:'min-height:50px'});input('气泡表现',p.bubble||'',v=>p.bubble=v,advanced,{style:'min-height:50px'});
  const positions=el('div',{class:'dve-positions'});advanced.append(positions);['左','上','右','下'].forEach((label,k)=>{const n=field(label+'边 %',el('input',{type:'number',min:0,max:100,step:.1,value:(viewBox(selected)[k]*100).toFixed(1)}),positions);n.disabled=!['layout','calibrate'].includes(mode);n.onfocus=checkpoint;n.onchange=()=>{const b=[...viewBox(selected)];b[k]=Number(n.value)/100;if(b.some(v=>!Number.isFinite(v)||v<0||v>1)||b[2]-b[0]<.005||b[3]-b[1]<.005){say('请填写画面内有效的区域边界。',true);return;}if(mode==='calibrate'){mapDraft[selected]=b;dirtyMap=true;updateButtons();}else{p.bbox=b;changed();}drawCanvas();};});
  const repair=field('选区修改要求',el('textarea',{value:repairDrafts[p.id]||'',placeholder:'只修气泡或手部等局部对象时填写；重绘完整区域可留空。',oninput:e=>repairDrafts[p.id]=e.target.value}),inspector);
  inspector.append(el('div',{class:'dve-muted',text:'更换对象轮廓时，请圈住整个对象并留少量背景。修改气泡要包含旧轮廓和尾巴；只改错字用“仅替换文字”。选区太紧可能截断新内容。'}));
  const renderOptions=el('details',{},el('summary',{text:'局部重绘设置'}));inspector.append(renderOptions);
  const strength=field('局部改动强度',el('input',{type:'number',min:.1,max:1,step:.05,value:patchBox?0.7:1}),renderOptions);
  renderOptions.append(el('div',{class:'dve-muted',text:'数值越低越保留原图，越高越按新提示重画。小范围修物体默认0.7，整格改画默认1；不会改变整页生成参数。'}));
  const exactTools=el('details',{},el('summary',{text:'精确选区处理（不调用AI）'}));inspector.append(exactTools);
  exactTools.append(el('div',{class:'dve-muted',text:'先用矩形框选小物件，再水平翻转。选区外保持不变，旧图可从历史恢复。只改变当前图片，不改提示词；框内文字也会翻转，请避开文字和不对称背景。'}));
  exactTools.append(el('button',{text:'水平翻转选区',disabled:!page.output,onclick:safe(async()=>{
   if(dirty)throw Error('还有内容或布局修改未出图，请先完成重绘，再处理选区。');if(patchPolygon)throw Error('水平翻转请使用矩形框选。');if(!patchBox)throw Error('请先用“框选局部修图”框住需要翻转的小物件。');
   if(dirtyMap)await save();await exactEdit('flip-region',{project:data.id,index,rev:page.rev,panel:selected+1,image_sha256:page.current_image_sha256,box:patchBox},'选区已水平翻转并保存为新版本。框外像素、提示词和种子保持，旧图可从历史恢复。');
  })}));
  const textTools=el('details',{},el('summary',{text:'仅替换文字（保留气泡与画面）'}));inspector.append(textTools);
  textTools.append(el('div',{class:'dve-muted',text:'先用“框选局部修图”只框住文字，不包含气泡边框。修路牌、信封等请选择“场景文字”，不会改人物对白。将选区填为指定底色，再精确排字；不调用模型。'}));
  const textKind=field('文字用途',el('select',{},el('option',{value:'dialogue',text:'对白 / 旁白'}),el('option',{value:'scene',text:'场景文字（路牌、信件等）'})),textTools);textKind.value=p.dialogue?.trim()?'dialogue':'scene';
  const exactText=field('准确替换文字',el('textarea',{value:p.dialogue||'',style:'min-height:60px'}),textTools),ink=field('文字颜色',el('input',{type:'color',value:'#000000'}),textTools),background=field('文字区底色',el('input',{type:'color',value:'#ffffff'}),textTools);
  const autoBackground=field('自动匹配周围底色',el('input',{type:'checkbox',checked:true,onchange:e=>background.disabled=e.target.checked}),textTools);background.disabled=true;
  textTools.append(el('div',{class:'dve-muted',text:'默认从选区周围取底色，适合纯色气泡；纹理、渐变和透视字仍建议用AI局部重绘。取消自动匹配可自选底色。'}));
  textTools.append(el('button',{text:'替换所选文字',disabled:!page.output,onclick:safe(async()=>{
   if(dirty)throw Error('还有内容或布局修改未出图，请先完成重绘，再单独修正文字。');if(patchPolygon)throw Error('精确排字请使用矩形框选文字，不能使用多边形圈选。');if(!patchBox)throw Error('请先用“框选局部修图”框住需要替换的文字。');if(!exactText.value.trim())throw Error('请填写准确替换文字。');
   if(dirtyMap)await save();await exactEdit('lettering',{project:data.id,index,rev:page.rev,panel:selected+1,image_sha256:page.current_image_sha256,box:patchBox,text:exactText.value.trim(),text_kind:textKind.value,foreground:ink.value,background:autoBackground.checked?'auto':background.value},'文字已精确替换并保存为新版本。框外像素保持，旧版本仍在历史中。');
  })}));
  inspector.append(el('div',{class:'dve-actions'},el('button',{class:'dm-primary',text:'只重绘所选区域',disabled:!page.output,onclick:safe(async()=>{if(!page.output)throw Error('请先生成整页。');if(mode==='polygon'&&polygonPoints.length&&!patchPolygon)throw Error('请先点击“闭合圈选”，再提交重绘。');if(patchBox&&!repair.value.trim())throw Error('圈选局部后，请填写选区修改要求。');const denoise=Number(strength.value);if(!Number.isFinite(denoise)||denoise<.1||denoise>1)throw Error('局部改动强度应在0.1到1之间。');await run({operation:'generate',kind:'漫画页',mode:'range',start:index+1,count:1,rerender:true,region_panel:selected+1,region_box:patchBox||viewBox(selected),region_polygon:patchPolygon||undefined,region_request:repair.value.trim(),region_denoise:denoise});})}),el('button',{text:'移除当前区域',disabled:draft.length<=1,onclick:()=>{if(!confirm('从本页草稿移除这个区域？保存前可撤销，历史图片仍保留。'))return;checkpoint();draft.splice(selected,1);mapDraft.splice(selected,1);dirtyMap=true;selected=Math.max(0,selected-1);dirty=true;patchBox=null;polygonPoints=[];patchPolygon=null;draw();}})));
  inspector.append(el('div',{class:'dve-muted',text:'AI润色只修改当前区域的提示词，不自动出图。调整布局、增减区域或同时改多个区域后，请整页重绘；只改一个区域内容时可局部重绘。'}));updateButtons();
 }
 function draw(){panelSelect.replaceChildren(...draft.map((p,i)=>el('option',{value:String(i),text:`区域 ${i+1} · ${(p.note||'待填写').slice(0,18)}`})));panelSelect.value=String(selected);drawCanvas();drawInspector();updateButtons();}
 async function save(){
  if(!dirty&&!dirtyMap)return;const contentChanged=dirty;
  if(dirty){if(draft.some(p=>!p.prompt?.trim()))throw Error('请为每个区域填写“画什么”，再保存。');const result=await request('edit',{project:data.id,collection:'pages',index,rev:page.rev,patch:{panels:draft}});data=result.project;page=clone(data.pages[index]);draft=clone(page.panels);dirty=false;}
  const calibrated=dirtyMap&&!!page.output;
  if(calibrated){const result=await request('calibrate',{project:data.id,index,rev:page.rev,image_sha256:page.current_image_sha256,boxes:Object.fromEntries(draft.map((p,i)=>[p.id,mapDraft[i]||p.bbox]))});data=result.project;page=clone(data.pages[index]);}
  dirtyMap=false;baselineMap=clone(mapDraft);onChanged(data);draw();say(calibrated?(contentChanged?'分区内容与成图区域均已保存；内容修改仍需重绘。':'成图区域已校准保存；原图、提示词和成图版本保持不变。'):'分区与提示词已保存。');
 }
 async function run(extra){
  if(extra.region_panel&&!imageReady())throw Error('成图预览尚未加载完成，暂不能局部重绘。');
  await save();if(extra.region_panel&&page.whole_page_dirty)throw Error('布局或全页内容已修改，请先整页重绘，再进行局部修图。');
  pendingAction={operation:extra.operation,panelId:draft[selected]?.id,before:clone(draft[selected])};busy=true;progress.submitting();updateButtons();try{await start(extra);say(extra.operation==='refine'?'AI正在润色当前区域，完成后这里会自动更新。':'正在后台绘制，完成后自动更新画布。');poll();}catch(e){pendingAction=null;busy=false;progress.error(e.message);updateButtons();throw e;}
 }
 async function poll(){if(closed)return;try{const r=await request('project/'+encodeURIComponent(data.id||data.project_id));if(closed)return;progress.update(r.job);if(!r.job){data=r.project;page=clone(data.pages[index]);draft=clone(page.panels);mapDraft=currentMap();baselineMap=clone(mapDraft);dirtyMap=false;busy=false;dirty=false;pendingAction=null;onChanged(data);draw();say('后台任务记录已失效，可能发生过服务重载。已保存内容保留，请检查当前提示词与图片，再重试未完成的操作；不会自动重复提交。',true);return;}if(r.job.status==='running'){say(r.job.phase||'后台处理中…');timer=setTimeout(poll,2000);return;}data=r.project;page=clone(data.pages[index]);draft=clone(page.panels);mapDraft=currentMap();baselineMap=clone(mapDraft);dirtyMap=false;busy=false;dirty=false;onChanged(data);draw();const refined=pendingAction?.operation==='refine',changed=refined&&['prompt','dialogue','note','bubble'].some(k=>JSON.stringify(draft.find(p=>p.id===pendingAction.panelId)?.[k])!==JSON.stringify(pendingAction.before?.[k]));say(r.job.error||(refined?(changed?'AI已更新当前区域内容；图片尚未重绘，可检查后点击“只重绘所选区域”。':'AI已处理，但当前区域内容未发生变化。可补充更具体的修改要求后重试；图片尚未重绘。'):'已完成，当前区域与成图已更新。'),r.job.status==='error');pendingAction=null;}catch(e){if(closed)return;say('暂时无法确认后台任务状态，正在重新连接；不会重复提交。'+e.message,true);timer=setTimeout(poll,4000);}}
 layer.addEventListener('keydown',e=>{if(e.key==='Escape'){e.preventDefault();close();}if(e.key==='Tab'){const focus=[...layer.querySelectorAll('button,input,textarea,select,summary')].filter(n=>!n.disabled&&n.getClientRects().length&&!n.closest('[inert]'));if(!focus.length)return;const first=focus[0],last=focus.at(-1);if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}});
 const resizeObserver=new ResizeObserver(()=>{if(!closed&&!drag)drawCanvas();});resizeObserver.observe(stage);
 draw();say('点击彩色区域，在右侧编辑“画什么”；可用AI润色，再单独重绘该区域。');closeButton.focus();
}
