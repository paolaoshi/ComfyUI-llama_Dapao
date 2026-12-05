import { openRegionEditor, DEFAULT_REGION_REFINE } from './manga_region_editor.js';
import { createMangaProgress } from './manga_progress.js';
import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';
import { createComicChoice, closeComicPicker } from './js/dapao_comic_picker.js';

const comicGroups=[
 ['风格与题材',['🛠️创作模式','🧲参考模式','🎨漫画风格','📚故事题材','🌈色彩']],
 ['分镜与节奏',['🧩分格方式','🔢格数','📖阅读方向','🎬镜头节奏','💥视觉表现']],
 ['对白与字效',['💬文字方式','🔤对白字形','✨强调字效','↕️文字排布','📚叙事走向','🗨️气泡表现']],
 ['参考与角色',Array.from({length:5},(_,i)=>[`📎参考${i+2}用途`,`🏷️参考${i+2}称呼`]).flat()]
];

const css = `
.dm-shade{position:fixed;inset:0;background:#080c14c9;z-index:10000;display:grid;place-items:center;font:14px/1.5 system-ui;color:#e9eef9}
.dm-shell{width:min(1460px,96vw);height:93vh;background:#151c29;border:1px solid #40516a;border-radius:16px;display:flex;flex-direction:column;box-shadow:0 24px 100px #0008;overflow:hidden}
.dm-head{display:flex;align-items:center;justify-content:space-between;padding:15px 22px;background:#1d2839;border-bottom:1px solid #354258}.dm-head strong{font-size:20px}.dm-small{font-size:12px;color:#adbad1}.dm-body{display:grid;grid-template-columns:310px 230px minmax(0,1fr);min-height:0;flex:1}.dm-col{overflow:auto;padding:18px;border-right:1px solid #354258}.dm-col:last-child{border:0}.dm-shell label{display:block;margin:10px 0 4px;color:#c0cde2}.dm-shell input:not([type=checkbox]),.dm-shell select,.dm-shell textarea{width:100%;box-sizing:border-box;background:#0e1521;color:#edf3ff;border:1px solid #40516a;border-radius:7px;padding:8px;font:inherit}.dm-shell textarea{min-height:90px;resize:vertical}.dm-shell button{border:1px solid #4e6080;background:#293950;color:#edf3ff;border-radius:7px;padding:8px 12px;cursor:pointer;font:inherit}.dm-shell button:hover{background:#3b5071}.dm-shell button:disabled{opacity:.45;cursor:wait}.dm-shell .dm-primary{background:#257d7a;border-color:#46b0aa}.dm-row{display:flex;gap:8px;align-items:center;margin:10px 0;flex-wrap:wrap}.dm-status{padding:10px 22px;background:#102b31;min-height:22px;white-space:pre-wrap}.dm-status.error{background:#542e37}.dm-entry{display:block!important;width:100%;text-align:left;margin-bottom:9px}.dm-entry.selected{border-color:#58d2c7;background:#244d52}.dm-entry img{width:100%;max-height:170px;object-fit:contain;background:#080d15;border-radius:5px}.dm-panel{background:#1c2738;border:1px solid #35475f;border-radius:9px;padding:14px;margin:13px 0}.dm-panel h4{margin:0 0 9px}.dm-image{max-width:100%;max-height:55vh;object-fit:contain;display:block;margin:auto;border-radius:6px}.dm-shell details{border-top:1px solid #354258;margin-top:16px;padding-top:10px}.dm-shell summary{cursor:pointer;color:#7de3d8}.dm-shell .dm-half{width:100px!important}.dm-empty{padding:36px 12px;color:#a7b9d1;text-align:center}.dm-dirty{color:#ffd587}.dm-note{padding:9px 0;color:#a7b9d1;font-size:12px}@media(max-width:950px){.dm-body{grid-template-columns:260px 170px minmax(320px,1fr);overflow:auto}.dm-shell{width:99vw;height:97vh}}
`;
function el(tag, attrs = {}, ...children) {
  const e=document.createElement(tag);
  for(const [k,v] of Object.entries(attrs)) {
    if(k.startsWith('on')) e.addEventListener(k.slice(2).toLowerCase(),v);
    else if(k==='text') e.textContent=v;
    else if(k==='class') e.className=v;
    else if(k in e) e[k]=v; else e.setAttribute(k,v);
  }
  for(const c of children.flat()) if(c!=null)e.append(typeof c==='string'?document.createTextNode(c):c);
  return e;
}
function widget(node,name){return node.widgets?.find(w=>w.name===name);}
function value(node,name){return widget(node,name)?.value;}
function set(node,name,v){const w=widget(node,name);if(w){w.value=v;w.callback?.(v);}app.graph.setDirtyCanvas(true,true);}
async function request(path, body){
  const r=await api.fetchApi('/dapao/manga/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const j=await r.json();if(!r.ok||j.error)throw Error(j.error||r.statusText);return j;
}
function imageUrl(desc){return api.apiURL('/view?'+new URLSearchParams({...desc,type:'output'}));}
function downloadText(text,title){const url=URL.createObjectURL(new Blob(['\ufeff'+text],{type:'text/plain;charset=utf-8'}));const a=el('a',{href:url,download:(title||'小说').replace(/[\\/:*?"<>|]/g,'_')+'.txt'});a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}

const v2css=`
.dm-settings-nav{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:12px}.dm-settings-nav button{border-color:#467daf;background:#203c5e;min-height:44px}

.dm-status{max-height:120px;overflow:auto;overflow-wrap:anywhere;flex-shrink:0}
.dm-shell{width:min(1580px,97vw);height:95vh}.dm-body{grid-template-columns:290px 230px minmax(0,1fr)}.dm-head{gap:12px;padding:12px 18px;flex-wrap:wrap}.dm-head strong{font-size:19px}.dm-head .dm-row{margin:0}.dm-head select{width:260px}.dm-col{padding:14px}.dm-entry{display:flex!important;gap:9px;align-items:center;min-height:58px;margin-bottom:7px}.dm-entry img{width:44px;height:58px;flex:none;object-fit:cover}.dm-entry .dm-small{font-size:11px}.dm-shell button{min-height:38px}.dm-shell button:focus-visible,.dm-shell input:focus-visible,.dm-shell textarea:focus-visible,.dm-shell select:focus-visible,.dm-shell summary:focus-visible{outline:3px solid #7ee5da;outline-offset:2px}.dm-tabs{display:flex;gap:6px;position:sticky;top:-14px;background:#151c29;z-index:2;padding:10px 0}.dm-step-title{font-size:14px;font-weight:700;color:#e9eef9;margin:14px 0 8px}.dm-source{margin:0!important;padding:0!important;border:0!important}.dm-source>summary{padding:10px 0;font-weight:700}.dm-source[open]>summary{border-bottom:1px solid #354258;margin-bottom:8px}.dm-help{background:#203447;border-radius:7px;padding:10px;color:#c6d8ed;font-size:12px}.dm-export-list a{display:inline-block;margin:5px 10px 0 0;color:#8be2d8}.dm-note{overflow-wrap:anywhere}.dm-primary{font-weight:600!important}.dm-wide{width:100%}.dm-toolbar{position:sticky;top:-14px;z-index:3;background:#151c29;padding:7px 0;border-bottom:1px solid #354258}.dm-canvas{display:table;position:relative;margin:12px auto;max-width:100%;line-height:0}.dm-canvas img{max-width:100%;max-height:48vh;display:block;width:auto}.dm-overlay{position:absolute;inset:0;pointer-events:none}.dm-overlay button{position:absolute;background:#32bdae15;border:2px solid #4fd1bd;border-radius:0;min-height:0;padding:0;pointer-events:auto;color:white;line-height:1.4}.dm-overlay button span{position:absolute;left:0;top:0;background:#176c67;padding:1px 5px;font-size:12px}.dm-overlay button.active{background:#44cfbe28;border:3px solid #ffd587}.dm-canvas.drawing{cursor:crosshair;touch-action:none}.dm-canvas.drawing .dm-overlay button{pointer-events:none}.dm-region{position:absolute;border:3px dashed #ffd587;background:#ffd58725;pointer-events:none;box-sizing:border-box}.dm-mini-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:7px}.dm-mini-grid label{font-size:11px}.dm-panel{padding:10px;margin:8px 0}.dm-panel>summary{font-weight:600}.dm-panel textarea{min-height:100px}.dm-panel .dm-row button{flex:1}.dm-panel summary .dm-small{display:block;font-weight:400;color:#adbad1}.dm-counts{display:flex;gap:10px;flex-wrap:wrap;padding:9px 0;color:#b5d7d3}.dm-empty{line-height:1.8}.dm-action-bar{display:flex;gap:8px;flex-wrap:wrap;position:sticky;bottom:-14px;background:#151c29;padding:10px 0;border-top:1px solid #354258;z-index:3}.dm-action-bar button{flex:1}.dm-shell a{color:#90ddd4}.dm-shell [hidden]{display:none!important}.dm-dialog-sub{z-index:10020}.dm-source textarea[readonly]{max-height:125px;opacity:.8}.dm-source-lock{font-size:12px;color:#c2cbd8;margin:7px 0}
@media(max-width:1100px){.dm-body{grid-template-columns:250px 190px minmax(0,1fr)}.dm-head select{width:210px}}
@media(max-width:760px){.dm-shell{width:100vw;height:100dvh;border-radius:0}.dm-body{display:flex;flex-direction:column;overflow:auto}.dm-col{overflow:visible;border:0;border-bottom:1px solid #354258;flex:none}.dm-col:nth-child(2){max-height:240px;overflow:auto}.dm-head{padding:8px 12px}.dm-head strong{font-size:16px}.dm-head select{width:min(210px,55vw)}.dm-canvas img{max-height:65vh}.dm-status{padding:8px 12px}.dm-toolbar,.dm-action-bar{position:static}.dm-head .dm-small{display:none}.dm-source{max-height:50vh;overflow:auto}.dm-settings-grid{grid-template-columns:1fr!important}.dm-shell button{min-height:42px}}
`;
const liveCss=`
.dm-job-progress{flex-shrink:0;background:#162c44;padding:10px 20px;border-bottom:1px solid #4878a6;display:grid;grid-template-columns:1fr auto;gap:5px 16px}.dm-job-progress strong{font-size:16px}.dm-job-progress progress{width:100%;height:14px;accent-color:#56b7ff;grid-column:1/-1}.dm-job-progress.error{background:#4d2730}.dm-job-progress .dm-small{overflow-wrap:anywhere}.dm-params{border:1px solid #4b78a4;border-radius:9px;padding:12px;background:#192b42;margin-bottom:14px}.dm-params h3{margin:0 0 8px;font-size:16px}.dm-params-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px}.dm-params-grid label{font-size:12px}.dm-params-grid input{min-width:0}.dm-prompt-actions{padding:10px;background:#203a50;border-radius:8px;margin:6px 0 14px}.dm-prompt-actions textarea{min-height:60px}.dm-prompt-actions button{min-height:42px}.dm-status{padding:6px 20px;min-height:18px;max-height:62px}.dm-head .dm-small{display:none}
.dm-guide{flex-shrink:0;padding:10px 18px;background:#101e30;border-bottom:1px solid #354b68}.dm-guide-nav{display:flex;gap:7px;flex-wrap:wrap}.dm-guide-nav button{flex:1;min-width:125px;font-size:13px}.dm-guide-nav button[aria-current=step]{background:#245f8b;border-color:#71c7ff}.dm-guide-help{margin-top:7px;color:#bdd0e6;font-size:12px}.dm-plan{padding:12px;border:1px solid #3c6080;border-radius:8px;margin:12px 0}.dm-run-summary{padding:10px;border:1px solid #427e86;background:#14343a;border-radius:8px;margin:10px 0;font-size:12px;line-height:1.7}.dm-step-next{width:100%;margin:8px 0}.dm-section-anchor{scroll-margin:12px}
@media(max-width:760px){.dm-guide{padding:7px 12px}.dm-guide-nav{flex-wrap:nowrap;overflow-x:auto}.dm-guide-nav button{flex:0 0 auto;min-width:110px}.dm-guide-help{font-size:11px}.dm-job-progress{display:block;padding:8px 12px}.dm-job-progress strong{font-size:14px}.dm-job-progress progress{display:block;margin:4px 0}.dm-params-grid{grid-template-columns:1fr 1fr}}
`;

const wizardCss=`
.dm-wizard[data-step="3"] .dm-postrender,.dm-wizard[data-step="3"] .dm-render-action{display:none!important}.dm-wizard .dm-upload-empty{display:flex;padding:35px;background:#192c41;border:1px dashed #6b94b8;border-radius:10px;min-height:150px;align-items:center;justify-content:center;margin:16px 0}.dm-wizard .dm-upload-empty button:first-child{font-size:17px;padding:15px 30px;background:#245c79;border-color:#74b5d3}.dm-wizard .dm-upload-empty button:nth-child(2){display:none}.dm-settings-embedded .dm-note:last-child{font-size:11px;line-height:1.8;color:#97acc5}

.dm-wizard{width:min(1620px,98vw);height:96vh;background:#111a28}.dm-wizard .dm-head{padding:14px 22px;background:#172438}.dm-wizard .dm-head strong{font-size:20px}.dm-workspace{display:flex;flex:1;min-height:0}.dm-wizard .dm-guide{width:210px;flex:0 0 210px;box-sizing:border-box;padding:24px 14px;background:#152235;border-right:1px solid #34465e;border-bottom:0;overflow:auto}.dm-rail-heading{font-size:12px;font-weight:700;color:#92a9c4;padding:0 12px 18px;letter-spacing:2px}.dm-wizard .dm-guide-nav{display:flex;flex-direction:column;gap:10px;overflow:visible}.dm-wizard .dm-guide-nav button{display:flex;align-items:flex-start;text-align:left;gap:12px;min-width:0;flex:none;width:100%;padding:14px 10px;border:1px solid transparent;background:transparent;min-height:76px}.dm-wizard .dm-guide-nav button:hover{background:#20354f}.dm-wizard .dm-guide-nav button[aria-current=step]{background:#24465d;border-color:#478f99}.dm-step-number{display:grid;place-items:center;flex:none;width:28px;height:28px;border:1px solid #50647d;border-radius:50%;color:#c5d4e7}.dm-guide-nav [aria-current=step] .dm-step-number{background:#64c8bd;color:#112a2c;border-color:#64c8bd}.dm-wizard .dm-guide-nav strong{display:block;font-size:15px;margin:2px 0 7px}.dm-wizard .dm-guide-nav small{display:block;font-size:11px;line-height:1.6;color:#b4c5d9}.dm-rail-note{white-space:pre-line;color:#90a6c0;font-size:12px;line-height:1.8;padding:24px 12px}.dm-stage{min-width:0;flex:1;display:flex;flex-direction:column}.dm-stage-head{padding:22px 30px 18px;border-bottom:1px solid #30445d;flex:none}.dm-eyebrow{font-size:11px;letter-spacing:2px;color:#6fc8c0}.dm-stage-head h2{font-size:25px;line-height:1.4;margin:6px 0;color:#eff5ff}.dm-wizard .dm-guide-help{font-size:13px;color:#b8c9de;line-height:1.7;margin:6px 0 0}.dm-wizard .dm-body{display:flex;flex:1;min-height:0;overflow:hidden;grid-template-columns:none}.dm-wizard .dm-col{padding:26px 30px;overflow:auto;border:0;min-width:0;max-height:none}.dm-wizard .dm-col:first-child{flex:1}.dm-wizard .dm-editor-stage .dm-col:nth-child(2){flex:0 0 185px;padding:18px 12px;background:#142236;border-right:1px solid #30445d}.dm-wizard .dm-editor-stage .dm-col:nth-child(3){flex:1;padding:20px}.dm-wizard .dm-editor-stage:not(.dm-editor-only) .dm-col:first-child{flex:0 0 240px;padding:18px;border-right:1px solid #30445d}.dm-stage-footer{display:flex;align-items:center;justify-content:space-between;gap:16px;flex:none;padding:14px 24px;border-top:1px solid #344a63;background:#172438}.dm-footer-hint{font-size:12px;color:#b4c6db;line-height:1.6}.dm-stage-footer .dm-row{margin:0;flex-wrap:nowrap}.dm-stage-footer button{min-width:100px;min-height:44px}.dm-stage-footer .dm-primary{padding:10px 24px}.dm-wizard .dm-status{font-size:12px;max-height:65px;background:#122d34;padding:5px 22px}.dm-wizard .dm-source{max-width:1050px;margin:auto!important;max-height:none;overflow:visible}.dm-wizard .dm-source>summary{display:none}.dm-wizard .dm-source textarea{min-height:260px;max-height:450px;line-height:1.8;font-size:15px;padding:14px}.dm-wizard .dm-source textarea[readonly]{max-height:360px;opacity:1}.dm-story-modes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:0 0 24px}.dm-story-modes button{text-align:left;padding:18px;min-height:96px;background:#1b2c42;border:1px solid #405674}.dm-story-modes button.selected{border:2px solid #65c7bc;background:#203f4c;padding:17px}.dm-story-modes strong,.dm-story-modes span{display:block}.dm-story-modes strong{font-size:16px;margin-bottom:8px}.dm-story-modes span{font-size:12px;color:#b5c9df}.dm-wizard .dm-params{padding:0;margin:0;display:grid;grid-template-columns:minmax(0,1fr) 275px;gap:28px;border:0;border-radius:0;background:transparent}.dm-settings-dock{min-width:0}.dm-settings-embedded>.dm-note{padding:0 0 14px!important;line-height:1.8}.dm-settings-embedded>[role=tablist]{gap:7px;flex-wrap:wrap;margin:0 0 10px}.dm-settings-embedded>[role=tablist] button{flex:1;padding:10px 8px;white-space:nowrap}.dm-param-aside{padding:18px;background:#192b40;border:1px solid #405975;border-radius:10px;align-self:start}.dm-param-aside h3{font-size:16px;margin:0 0 14px}.dm-wizard .dm-settings-grid{grid-template-columns:repeat(2,minmax(0,1fr))!important;gap:18px!important}.dm-wizard .dm-plan{max-width:850px;margin:0 auto;padding:24px;background:#192b40;line-height:1.9}.dm-wizard .dm-plan .dm-step-title{font-size:19px;margin-top:0}.dm-planning-summary{white-space:pre-line;border-top:1px solid #3c536b;padding-top:20px;margin-top:20px;line-height:2;color:#d1dfef}.dm-generation-form{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:32px;max-width:1050px;margin:auto}.dm-generation-form h3{margin:0 0 16px;font-size:18px}.dm-generation-scope>.dm-step-title{display:none}.dm-generation-settings{border-left:1px solid #354b64;padding-left:28px}.dm-generation-settings details{margin-top:0;border:0;padding-top:0}.dm-generation-settings details>summary{margin-bottom:14px}.dm-generation-form .dm-run-summary{margin-top:22px;font-size:13px}.dm-wizard .dm-job-progress{position:relative;padding:10px 190px 10px 22px}.dm-pause-top{position:absolute;right:20px;top:12px}.dm-wizard .dm-progress-idle{display:none}.dm-wizard .dm-job-progress.error{display:grid}.dm-wizard .dm-prompt-actions .dm-row{margin:0}.dm-wizard .dm-prompt-actions details{margin-top:9px;padding-top:8px}.dm-wizard .dm-editor-stage .dm-toolbar{top:-20px}.dm-wizard .dm-editor-stage .dm-action-bar{bottom:-20px}
@media(max-width:1150px){.dm-wizard .dm-guide{width:180px;flex-basis:180px;padding:20px 10px}.dm-wizard .dm-params{grid-template-columns:minmax(0,1fr) 230px;gap:18px}.dm-wizard .dm-settings-grid{grid-template-columns:1fr!important}.dm-wizard .dm-col{padding:20px}.dm-wizard .dm-editor-stage:not(.dm-editor-only) .dm-col:first-child{flex-basis:210px}.dm-stage-head{padding:18px 22px}.dm-stage-head h2{font-size:22px}}
@media(max-width:850px){.dm-workspace{flex-direction:column}.dm-wizard .dm-guide{width:100%;flex:0 0 auto;padding:8px 10px;border-right:0;border-bottom:1px solid #34465e;overflow:hidden}.dm-rail-heading,.dm-rail-note,.dm-wizard .dm-guide-nav small{display:none}.dm-wizard .dm-guide-nav{flex-direction:row;gap:6px;overflow:auto}.dm-wizard .dm-guide-nav button{flex:0 0 auto;width:auto;min-height:44px;padding:8px;gap:7px;align-items:center}.dm-wizard .dm-guide-nav strong{font-size:12px;margin:0}.dm-step-number{width:22px;height:22px;font-size:11px}.dm-wizard .dm-params{grid-template-columns:1fr}.dm-param-aside{order:-1}.dm-wizard .dm-settings-grid{grid-template-columns:repeat(2,minmax(0,1fr))!important}.dm-stage-head{padding:14px 18px}.dm-stage-head h2{font-size:21px}.dm-wizard .dm-guide-help{font-size:12px}.dm-generation-form{gap:20px}.dm-wizard .dm-editor-stage{flex-wrap:wrap;overflow:auto;display:block}.dm-wizard .dm-editor-stage .dm-col:nth-child(2){max-height:220px;overflow:auto}.dm-wizard .dm-editor-stage .dm-col{overflow:visible;max-height:none}.dm-stage-footer{padding:10px 14px}.dm-stage-footer button{min-width:70px}.dm-stage-footer .dm-primary{padding:10px 14px}.dm-footer-hint{font-size:11px}.dm-wizard .dm-job-progress{padding-right:22px}.dm-pause-top{position:static;grid-column:1/-1}.dm-pause-top button{min-height:32px;padding:4px 10px}}
@media(max-width:560px){.dm-wizard{width:100vw;height:100dvh;border-radius:0}.dm-wizard .dm-head{padding:10px 12px}.dm-stage-head{padding:12px 16px}.dm-eyebrow{display:none}.dm-stage-head h2{font-size:20px}.dm-wizard .dm-col{padding:16px}.dm-story-modes{grid-template-columns:1fr;gap:8px;margin-bottom:16px}.dm-story-modes button{min-height:58px;padding:12px;display:flex;justify-content:space-between;align-items:center;gap:8px}.dm-story-modes button.selected{padding:11px}.dm-story-modes strong{font-size:14px;margin:0}.dm-story-modes span{font-size:11px}.dm-wizard .dm-source textarea{min-height:210px}.dm-generation-form{grid-template-columns:1fr}.dm-generation-settings{padding:20px 0 0;border-left:0;border-top:1px solid #354b64}.dm-wizard .dm-settings-grid{grid-template-columns:1fr!important}.dm-stage-footer{align-items:flex-start;flex-direction:column;gap:6px}.dm-stage-footer .dm-row{width:100%;justify-content:space-between}.dm-stage-footer .dm-primary{flex:1}.dm-wizard .dm-status{max-height:48px}.dm-settings-embedded>[role=tablist] button{font-size:12px}.dm-wizard .dm-source[open]>summary{display:none}}
@media(prefers-reduced-motion:reduce){.dm-wizard *{scroll-behavior:auto!important;animation:none!important;transition:none!important}}
`;

let fieldId=0;
function accessibleField(label,input,parent){const id='dm-field-'+(++fieldId);input.id=id;parent.append(el('label',{text:label,htmlFor:id}),input);return input;}
function focusDialog(layer,onClose){
  const previous=document.activeElement;
  layer.setAttribute('role','dialog');layer.setAttribute('aria-modal','true');
  layer.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&layer===[...document.querySelectorAll('.dm-shade')].at(-1)){e.preventDefault();e.stopPropagation();onClose();}
    if(e.key!=='Tab')return;
    const focus=[...layer.querySelectorAll('button:not(:disabled),input:not(:disabled),select:not(:disabled),textarea:not(:disabled),a[href],summary')].filter(x=>x.getClientRects().length);
    if(!focus.length)return;
    const first=focus[0],last=focus.at(-1);
    if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
    else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}
  });
  queueMicrotask(()=>layer.querySelector('button:not(:disabled),input:not(:disabled),select:not(:disabled)')?.focus());
  return ()=>previous?.isConnected&&previous.focus();
}
function openStudio(node){
  const existing=document.querySelector('.dm-shade');if(existing){existing.querySelector('button')?.focus();return;}
  const oldStyle=document.getElementById('dm-style');if(oldStyle)oldStyle.textContent=css+v2css+liveCss+wizardCss;else document.head.append(el('style',{id:'dm-style',text:css+v2css+liveCss+wizardCss}));
  let state=null,selection={collection:'pages',index:0},selectedPanel=0,dirty=false,sourceDirty=false,lastList='',closed=false,polling=false,busy=false,holdUntil=0,regionRect=null,saveCurrent=null,pendingSave=null,loadingProject=true,readEpoch=0;
  let submitting=false;
  const progress=createMangaProgress(api,app,el);
  const refineDrafts={};let qualityFilter='all';
  const shade=el('div',{class:'dm-shade'}),shell=el('section',{class:'dm-shell'}),status=el('div',{class:'dm-status',text:'正在读取作品…',role:'status','aria-live':'polite'});
  shade.setAttribute('aria-label','连续漫画工作台');
  const sourceCol=el('div',{class:'dm-col'}),listCol=el('div',{class:'dm-col'}),detail=el('div',{class:'dm-col'});
  const mark=(msg,error=false,fromPoll=false)=>{if(fromPoll&&Date.now()<holdUntil)return;if(!fromPoll)holdUntil=Date.now()+6500;status.textContent=msg;status.classList.toggle('error',error);};
  const safely=fn=>async()=>{try{await fn();}catch(e){mark(e.message||String(e),true);}};
  let returnFocus=()=>{};
  const close=()=>{if(pendingSave){mark('正在保存，请完成后再关闭。');return;}if((dirty||sourceDirty)&&!confirm('还有未提交的正文或分格修改，确定关闭？建议先提交或下载正文。'))return;sync();closed=true;clearInterval(timer);progress.dispose();closeComicPicker();shade.remove();returnFocus();};
  const projectSelect=el('select',{'aria-label':'打开已有作品'}),newButton=el('button',{text:'＋ 新建作品',onclick:safely(newProject)});
  shell.append(el('header',{class:'dm-head'},el('div',{},el('strong',{text:'连续漫画工作台'}),el('div',{class:'dm-small',text:'① 准备故事与参考　② 生成漫画　③ 校稿确认　④ 导出成书'})),el('div',{class:'dm-row'},projectSelect,newButton,el('button',{text:'关闭',onclick:close}))),progress.root,status,el('div',{class:'dm-body'},sourceCol,listCol,detail));shade.append(shell);document.body.append(shade);returnFocus=focusDialog(shade,close);
  const directionInput=node.inputs?.findIndex(i=>i.name==='comic_direction');
  const core=directionInput>=0?node.getInputNode(directionInput):null;
  const setup=el('details',{class:'dm-source',open:true},el('summary',{text:'① 导入故事'})),setupBody=el('div');setup.append(setupBody);sourceCol.append(setup);
  const key=el('input',{value:value(node,'project_id'),'aria-label':'作品编号',readOnly:true});
  const sourceMode=accessibleField('从哪里开始',el('select',{},el('option',{value:'upload',text:'上传整本小说'}),el('option',{value:'text',text:'粘贴已有剧情'}),el('option',{value:'novel',text:'一句话先写成小说'})),setupBody);
  sourceMode.value=value(node,'source_file')?'upload':'text';
  const source=accessibleField('小说正文或创意',el('textarea',{value:value(node,'source'),placeholder:'粘贴完整故事，或切换到“一句话先写成小说”。'}),setupBody);
  const uploadName=el('div',{class:'dm-note',text:node.properties?.mangaUploadLabel||'支持 TXT / MD / DOCX / EPUB，上传后先检查正文再拆页。'}),upload=el('input',{type:'file',accept:'.txt,.md,.docx,.epub',hidden:true});
  const uploadRow=el('div',{class:'dm-row'},el('button',{text:'选择小说文件',onclick:()=>upload.click()}),el('button',{text:'清除文件',onclick:()=>{set(node,'source_file','');source.readOnly=false;source.value='';uploadName.textContent='已清除文件，可重新上传或粘贴正文。';sourceDirty=true;}}));
  setupBody.append(uploadRow,upload,uploadName);
  const chaptersRow=el('div'),chapters=accessibleField('小说章节数（1～36章）',el('input',{type:'number',min:1,max:36,step:1,value:value(node,'novel_chapters')||3}),chaptersRow);setupBody.append(chaptersRow);
  const advancedSetup=el('details',{},el('summary',{text:'补充要求与高级参数'}));setupBody.append(advancedSetup);
  const style=accessibleField('补充要求（可留空）',el('textarea',{value:value(node,'style'),placeholder:'例如：保留原文对白、节奏舒缓。风格请在点选区选择。'}),advancedSetup);
  // Keep the legacy value for existing project fingerprints; automatic layout uses the core's 0 setting.
  const density=el('input',{type:'hidden',value:value(node,'panels_per_page')});
  const seed=accessibleField('作品种子（自动保留）',el('input',{type:'number',min:0,max:4294967295,value:value(node,'seed')}),advancedSetup);accessibleField('作品编号（自动创建）',key,advancedSetup);
  const settingsSummary=el('div',{class:'dm-note'});
  const sync=()=>{set(node,'project_id',key.value.trim());set(node,'source',source.value);set(node,'style',style.value);set(node,'panels_per_page',Number(density.value));set(node,'seed',Number(seed.value));set(node,'operation','续用或自动规划');};
  for(const input of [source,style,density,seed])input.addEventListener('input',()=>{sourceDirty=true;sync();});
  function modeView(){const locked=!!state?.pages?.length||state?.status==='planning';sourceMode.disabled=locked;source.disabled=locked;style.disabled=locked;density.disabled=locked;seed.disabled=locked;uploadRow.hidden=sourceMode.value!=='upload'||locked;chaptersRow.hidden=sourceMode.value!=='novel'||locked;source.readOnly=sourceMode.value==='upload'&&!!value(node,'source_file');source.placeholder=sourceMode.value==='novel'?'写一句故事创意，AI先补成完整小说；确认正文后再拆漫画。':sourceMode.value==='upload'?'上传后在这里预览正文。':'粘贴完整故事或剧情。';plan.textContent=state?.status==='writing'?'继续创作小说':state?.status==='novel_ready'?'确认正文，开始拆页':sourceMode.value==='novel'?'生成完整小说':'分析故事并拆页';plan.disabled=loadingProject||busy||locked&&state?.status==='ready';}
  sourceMode.onchange=()=>{if(sourceMode.value!=='upload'){set(node,'source_file','');source.readOnly=false;uploadName.textContent='使用输入框里的内容。';}modeView();};
  upload.onchange=safely(async()=>{const file=upload.files[0];if(!file)return;const f=new FormData();f.append('file',file);mark('正在上传并读取小说…');const r=await api.fetchApi('/dapao/manga/upload',{method:'POST',body:f});const j=await r.json();if(!r.ok||j.error)throw Error(j.error||'上传失败');set(node,'source_file',j.name);source.value=j.preview||'';source.readOnly=true;sourceDirty=true;node.properties??={};node.properties.mangaUploadLabel=`${j.filename} · ${j.characters.toLocaleString()}字`;uploadName.textContent=node.properties.mangaUploadLabel+' · 此处显示开头预览，拆页读取完整文件。';sync();mark('整本小说已上传。点“分析故事并拆页”继续。');});
  async function listProjects(){const j=await request('projects');projectSelect.replaceChildren();if(!j.projects.some(p=>p.id===key.value))projectSelect.append(el('option',{value:key.value,text:'新作品 · 尚未保存'}));for(const p of j.projects)projectSelect.append(el('option',{value:p.id,text:`${p.title||p.id}${p.pages?' · '+p.pages+'页':''}`}));projectSelect.value=key.value;}
  async function switchProject(id,isNew=false){if(pendingSave){mark('正在保存，请完成后再切换作品。');projectSelect.value=key.value;return;}if(dirty||sourceDirty){if(!confirm('当前还有未保存的输入，确定切换作品？')){projectSelect.value=key.value;return;}}readEpoch++;loadingProject=true;generate.disabled=true;plan.disabled=true;holdUntil=0;mark('正在读取作品…',false,true);dirty=false;sourceDirty=false;key.value=id;qualityFilter='all';guideStep=0;settingsDock.replaceChildren();set(node,'project_id',id);set(node,'source_file','');state=null;lastList='';selection={collection:'pages',index:0};selectedPanel=0;regionRect=null;source.value='';style.value='';source.scrollTop=0;sourceCol.scrollTop=0;listCol.scrollTop=0;detail.scrollTop=0;setup.open=true;if(isNew){for(let i=1;i<=6;i++){const l=core?.getInputNode(core.inputs.findIndex(n=>n.name===`🖼️参考图${i}`));if(l)l.mode=4;}if(core){set(core,'🧲参考模式','自动参考');set(core,'🔢格数',0);if(['四格短篇','单幅跨格大场面'].includes(value(core,'🧩分格方式')))set(core,'🧩分格方式','按风格自动');}sourceMode.value='upload';seed.value=Math.floor(Math.random()*4294967295);uploadName.textContent='新作品：先上传小说、粘贴剧情或输入一句话创意。';}sync();sourceCol.inert=true;listCol.inert=true;detail.inert=true;projectSelect.disabled=true;newButton.disabled=true;try{while(polling&&!closed)await new Promise(resolve=>setTimeout(resolve,20));if(closed)return;await refresh();await listProjects();modeView();renderDetail();updateSettingsSummary();}finally{sourceCol.inert=false;listCol.inert=false;detail.inert=false;projectSelect.disabled=false;newButton.disabled=false;}}
  async function newProject(){await switchProject('comic-'+new Date().toISOString().replace(/\D/g,'').slice(0,14)+'-'+Math.random().toString(36).slice(2,6),true);}
  projectSelect.onchange=safely(()=>switchProject(projectSelect.value));
  function restoreBookSettings(){
    if(!core||!state)return;
    const ratio=app.graph._nodes.find(n=>n.comfyClass==='GoohaiRatioAndResolution');
    if(ratio&&state.render_settings)for(const [name,v] of Object.entries(state.render_settings))set(ratio,name,v);
    else if(ratio){const t=state.pages?.find(p=>p.history?.length)?.history?.at(-1)?.ticket;if(t?.width&&t?.height){set(ratio,'比例','自定义宽高');set(ratio,'自定宽度',t.width);set(ratio,'自定高度',t.height);}}

    const lines=(state.comic_direction||'').split('\n');
    for(const w of core.widgets||[]){
      const line=lines.find(x=>x.startsWith(w.name+'：'));
      if(line!==undefined){const v=line.slice(w.name.length+1);set(core,w.name,w.name==='🔢格数'?Number(v):v);}
    }
    for(let slot=1;slot<=6;slot++){
      const loader=core.getInputNode(core.inputs.findIndex(i=>i.name===`🖼️参考图${slot}`));
      if(!loader)continue;
      const saved=state.reference_inputs?.['reference_'+slot];
      if(saved){const filename=(saved.subfolder?saved.subfolder+'/':'')+saved.filename;set(loader,'image',filename+' ['+(saved.type||'output')+']');loader.mode=0;}
      else loader.mode=4;
    }
    core.onConfigure?.(core.serialize());settingsDock.replaceChildren();
  }
  function updateSettingsSummary(){
    updateQuickParameters();
    if(!core){settingsSummary.textContent='请连接原版漫画创造大师节点。';return;}
    const styleInput=core.getInputNode(core.inputs.findIndex(i=>i.name==='🖼️参考图1'));
    const strong=value(core,'🧲参考模式')==='强参考'&&(state?!!state.reference_inputs?.reference_1:styleInput?.mode===0);
    settingsSummary.textContent=[strong?'画风 / 色彩：参考1（强参考）':'🎨漫画风格：'+value(core,'🎨漫画风格')+' · 🌈色彩：'+value(core,'🌈色彩'),'每页格数：'+(Number(value(core,'🔢格数'))>0?'自定义 '+value(core,'🔢格数')+' 格':'AI 按剧情安排'),...['🧩分格方式','🗨️气泡表现'].map(k=>k+'：'+value(core,k))].join(' · ');
  }
  function openSettings(initialTab=0,embedded=false){
    if(!core)throw Error('工作流缺少漫画创造大师节点。');
    const locked=!!state?.comic_direction;
    const layer=el('div',{class:embedded?'dm-settings-host':'dm-shade',style:embedded?'':'z-index:10020'}),box=el('section',{class:embedded?'dm-settings-embedded':'dm-shell',style:embedded?'':'width:min(1100px,96vw);height:88vh'});
    const body=el('div',{style:'padding:22px;overflow:auto;flex:1'}),tabs=el('div',{class:'dm-row',role:'tablist',style:'padding:0 22px'});
    let restoreFocus=()=>{};const dismiss=()=>{closeComicPicker();layer.remove();core.onConfigure?.(core.serialize());updateSettingsSummary();restoreFocus();};
    box.append(el('header',{class:'dm-head'},el('strong',{text:'② 整本创作设置'}),el('button',{text:'完成设置',onclick:dismiss})),el('div',{class:'dm-note',style:'padding:12px 22px',text:locked?'本书已锁定设置。下面可查看选项和效果；更换整本设定请使用新作品编号。':'在这里完成全部创作设置。悬浮选项可看效果预览；AI 格数随每页剧情安排，总页数由完整故事决定。'}),tabs,body);layer.append(box);if(embedded){box.firstElementChild.remove();body.style.padding='12px 0';tabs.style.padding='0';settingsDock.replaceChildren(layer);}else{document.body.append(layer);restoreFocus=focusDialog(layer,dismiss);}
    const ratio=app.graph._nodes.find(n=>n.comfyClass==='GoohaiRatioAndResolution');
    if(ratio&&!embedded){
      const dimensions=el('div',{style:'padding:0 22px 12px'}),presets={'页漫 · 1280 × 1920':[1280,1920],'竖条 · 832 × 2496':[832,2496],'横向大场面 · 1920 × 1280':[1920,1280]};
      const size=accessibleField('成书画幅',el('select',{disabled:locked},...['保留当前尺寸',...Object.keys(presets),'自定义尺寸'].map(t=>el('option',{value:t,text:t}))),dimensions);
      const current=[Number(value(ratio,'自定宽度')),Number(value(ratio,'自定高度'))];
      if(value(ratio,'比例')==='自定义宽高')size.value=Object.keys(presets).find(k=>presets[k].every((v,i)=>v===current[i]))||'自定义尺寸';
      const custom=el('div',{class:'dm-row',hidden:size.value!=='自定义尺寸'});
      const width=accessibleField('宽度（像素）',el('input',{type:'number',min:256,max:8192,step:32,value:current[0],disabled:locked}),custom);
      const height=accessibleField('高度（像素）',el('input',{type:'number',min:256,max:8192,step:32,value:current[1],disabled:locked}),custom);
      for(const [input,name] of [[width,'自定宽度'],[height,'自定高度']])input.onchange=()=>{const n=Number(input.value);if(!Number.isInteger(n)||n<256||n>8192||n%32){input.value=value(ratio,name);mark('尺寸请输入256到8192之间、32的整数倍。',true);return;}set(ratio,'比例','自定义宽高');set(ratio,name,n);};
      size.onchange=()=>{custom.hidden=size.value!=='自定义尺寸';const pair=presets[size.value];if(pair){set(ratio,'比例','自定义宽高');set(ratio,'自定宽度',pair[0]);set(ratio,'自定高度',pair[1]);width.value=pair[0];height.value=pair[1];}else if(!custom.hidden){set(ratio,'比例','自定义宽高');}};
      dimensions.append(custom,el('div',{class:'dm-small',text:'竖条建议长画幅，横向大场面建议横版。自定义尺寸也在这里设置，开始拆书后与作品一起锁定。'}));
      box.insertBefore(dimensions,tabs);
    }
    let active=Math.max(0,Math.min(3,initialTab));
    function draw(){
      closeComicPicker();body.replaceChildren();tabs.replaceChildren();
      comicGroups.forEach(([name],i)=>tabs.append(el('button',{text:name,role:'tab','aria-selected':String(i===active),class:i===active?'dm-primary':'',onclick:()=>{active=i;draw();}})));
      const grid=el('div',{class:'dm-settings-grid',style:'display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px'});body.append(grid);const referenceCards={};
      if(active===3){
        body.prepend(el('div',{class:'dm-note',text:'参考1固定画风；参考2～6可选角色、场景、分格布局、道具、姿势动作。每个入口沿用原版绑定，分析后保存到当前作品。新作品可启用/停用、上传或替换。'}));
        for(let slot=1;slot<=6;slot++){
          const idx=core.inputs.findIndex(i=>i.name===`🖼️参考图${slot}`),loader=core.getInputNode(idx);
          const card=el('div',{class:'dm-panel'},el('strong',{text:`参考${slot}${slot===1?' · 画风（固定）':''}`}));
          const saved=state?.reference_inputs?.['reference_'+slot];
          const enabled=state?!!saved:loader?.mode===0;
          if(saved)card.append(el('img',{src:imageUrl(saved),style:'width:100%;height:180px;object-fit:contain'}));
          else if(!state&&loader?.mode===0&&value(loader,'image'))card.append(el('img',{src:api.apiURL('/view?'+new URLSearchParams({filename:value(loader,'image'),type:'input'})),style:'width:100%;height:180px;object-fit:contain'}));
          else card.append(el('div',{class:'dm-empty',text:'未启用；可上传参考图'}));
          if(loader){
            const choose=el('input',{type:'file',accept:'image/*',hidden:true});
            choose.onchange=safely(async()=>{const file=choose.files[0];if(!file)return;mark(`正在上传参考${slot}：${file.name}…`);const form=new FormData();form.append('image',file);form.append('type','input');form.append('overwrite','false');const r=await api.fetchApi('/upload/image',{method:'POST',body:form});const j=await r.json();if(!r.ok)throw Error(j.error||'图片上传失败');const name=(j.subfolder?j.subfolder+'/':'')+j.name;set(loader,'image',name);loader.mode=0;mark(`参考${slot}已上传并启用：${name}`);draw();});
            card.append(el('div',{class:'dm-row'},el('button',{text:enabled?'已启用 · 点击停用':'已停用 · 点击启用',disabled:locked,onclick:()=>{loader.mode=loader.mode===0?4:0;app.graph.setDirtyCanvas(true,true);draw();}}),el('button',{text:'上传／替换图片',disabled:locked,onclick:()=>choose.click()})),choose);
          }
          referenceCards[slot]=card;grid.append(card);
        }
      }
      for(const name of comicGroups[active][1]){
        const w=widget(core,name);if(!w||(embedded&&name==='🔢格数'))continue;
        const card=el('div',{},el('label',{text:name==='🔢格数'?'每页如何分格':name}));
        const commit=v=>{if(locked){mark('本书设置已锁定。更换设定请使用新作品编号。');return;}set(core,name,v);if(name==='🧩分格方式'&&['四格短篇','单幅跨格大场面'].includes(v))set(core,'🔢格数',v==='四格短篇'?4:1);updateSettingsSummary();draw();};
        if(name==='🔢格数'){
          const fixed=Number(w.value)>0;
          const strategy=accessibleField('格数安排',el('select',{disabled:locked},el('option',{value:'auto',text:'AI 按剧情安排（每页可不同）'}),el('option',{value:'custom',text:'自定义固定格数'})),card);
          strategy.value=fixed?'custom':'auto';
          strategy.onchange=()=>{if(strategy.value==='auto'&&['四格短篇','单幅跨格大场面'].includes(value(core,'🧩分格方式')))set(core,'🧩分格方式','按风格自动');commit(strategy.value==='auto'?0:4);};
          if(fixed){const number=accessibleField('每页固定几格',el('input',{type:'number',min:1,step:1,value:w.value,disabled:locked}),card);number.onchange=()=>{const n=Number(number.value);if(!Number.isSafeInteger(n)||n<1){number.value=w.value;mark('自定义格数请输入正整数。',true);return;}if(['四格短篇','单幅跨格大场面'].includes(value(core,'🧩分格方式'))&&n!==(value(core,'🧩分格方式')==='四格短篇'?4:1))set(core,'🧩分格方式','按风格自动');commit(n);};}
          card.append(el('div',{class:'dm-note',text:fixed?'每页严格使用指定格数。四格短篇和单幅大场面会同步格数；切回AI时解除固定格数。':'由AI按每页的动作、对白和留白决定格数，不给每页套同一个数字。画风、角色和阅读方向仍保持一致。'}));
        }
        else if(name.startsWith('🏷️')){const input=el('input',{'aria-label':name==='🔢格数'?'每页格数（0自动）':name,type:name==='🔢格数'?'number':'text',min:0,value:w.value,disabled:locked,onchange:()=>{const v=name==='🔢格数'?Number(input.value):input.value;if(name==='🔢格数'&&(!Number.isSafeInteger(v)||v<0)){input.value=w.value;return;}commit(v);}});card.append(input);}
        else card.append(createComicChoice(name,w,commit));
        if(active===3){const slot=Number(name.match(/参考(\d+)/)?.[1]);referenceCards[slot]?.append(card);}else grid.append(card);
      }
      body.append(el('div',{class:'dm-note',text:'风格、布局和字形由原有模型与Skill实现，效果预览用于选择方向，不保证逐像素复刻。自动拆书使用智能扩写或忠实整理；手动直通不调用AI拆书。'}));
    }
    draw();
  }
  const settingsNav=el('div',{class:'dm-settings-nav'});
  comicGroups.forEach(([label],i)=>settingsNav.append(el('button',{text:label,onclick:safely(()=>openSettings(i))})));
  const settingsDock=el('div',{class:'dm-settings-dock'});
  const parameterPanel=el('section',{class:'dm-params'},el('h3',{text:'② 选择画风、分格与尺寸'}),settingsNav);
  const quickPresets={'页漫 2:3 · 1280×1920':[1280,1920],'方形 1:1 · 1536×1536':[1536,1536],'条漫 1:3 · 832×2496':[832,2496],'横版 3:2 · 1920×1280':[1920,1280]};
  const quickSize=accessibleField('画幅预设',el('select',{},...Object.keys(quickPresets).map(text=>el('option',{value:text,text})),el('option',{value:'custom',text:'自定义宽高'})),parameterPanel);
  const quickGrid=el('div',{class:'dm-params-grid'});parameterPanel.append(quickGrid);
  function quickField(label,input){const box=el('div');quickGrid.append(box);return accessibleField(label,input,box);}
  const quickPanels=quickField('每页格数',el('select',{},el('option',{value:'auto',text:'AI 按剧情安排'}),el('option',{value:'fixed',text:'自定义固定格数'})));
  const quickCount=quickField('固定格数',el('input',{type:'number',min:1,step:1,value:4}));
  const quickWidth=quickField('宽度（像素）',el('input',{type:'number',min:256,max:8192,step:32}));
  const quickHeight=quickField('高度（像素）',el('input',{type:'number',min:256,max:8192,step:32}));quickPanels.parentElement.style.gridColumn='1/-1';quickCount.parentElement.style.gridColumn='1/-1';
  const ratioNode=app.graph._nodes.find(n=>n.comfyClass==='GoohaiRatioAndResolution');
  const bookNote=el('div',{class:'dm-note'}),copyVersion=el('button',{class:'dm-wide',text:'用当前故事创建可改参数的新版本',onclick:safely(async()=>{
    const text=state?.source||source.value,extra=style.value,oldSeed=seed.value;
    const refs=Array.from({length:6},(_,i)=>{const loader=core?.getInputNode(core.inputs.findIndex(n=>n.name===`🖼️参考图${i+1}`));return loader?{loader,image:value(loader,'image'),mode:loader.mode}:null;});
    await newProject();sourceMode.value='text';source.value=text;style.value=extra;seed.value=oldSeed;
    for(const r of refs)if(r){set(r.loader,'image',r.image);r.loader.mode=r.mode;}
    sourceDirty=true;sync();modeView();updateSettingsSummary();mark('已建立新版本草稿，可调整格数和尺寸后重新拆页；原作品及图片保留。');
  })});parameterPanel.append(bookNote,copyVersion,settingsSummary);const paramsNext=el('button',{class:'dm-step-next',text:'下一步：拆解剧情',onclick:()=>goStep(3)});parameterPanel.append(paramsNext);sourceCol.append(parameterPanel);
  function updateQuickParameters(){
    if(!core)return;const fixed=Number(value(core,'🔢格数'))>0,locked=!!state?.comic_direction;
    quickPanels.value=fixed?'fixed':'auto';if(document.activeElement!==quickCount)quickCount.value=fixed?value(core,'🔢格数'):4;quickCount.parentElement.hidden=!fixed;
    if(document.activeElement!==quickWidth)quickWidth.value=value(ratioNode,'自定宽度');if(document.activeElement!==quickHeight)quickHeight.value=value(ratioNode,'自定高度');
    quickSize.value=Object.keys(quickPresets).find(k=>quickPresets[k][0]===Number(quickWidth.value)&&quickPresets[k][1]===Number(quickHeight.value))||'custom';paramsNext.textContent=locked?'下一步：检查已拆分镜':'下一步：拆解剧情';paramsNext.disabled=busy;
    for(const field of [quickSize,quickPanels,quickCount,quickWidth,quickHeight])field.disabled=locked||busy;
    copyVersion.hidden=!locked;copyVersion.disabled=busy;
    bookNote.textContent=locked?`本书已拆 ${state.pages?.length||0} 页，格数与画幅已保存。修改整本方案可在下方创建新版本；每页区域可在右侧编辑。`:'格数按每页计算；总页数由故事决定。更多风格、分格样式、气泡与参考图点上方四个按钮。';
  }
  quickSize.onchange=()=>{const pair=quickPresets[quickSize.value];if(pair){set(ratioNode,'比例','自定义宽高');set(ratioNode,'自定宽度',pair[0]);set(ratioNode,'自定高度',pair[1]);quickWidth.value=pair[0];quickHeight.value=pair[1];updateQuickParameters();}else quickWidth.focus();};
  quickPanels.onchange=()=>{set(core,'🔢格数',quickPanels.value==='auto'?0:Number(quickCount.value)||4);if(['四格短篇','单幅跨格大场面'].includes(value(core,'🧩分格方式')))set(core,'🧩分格方式','按风格自动');updateSettingsSummary();};
  quickCount.onchange=()=>{const n=Number(quickCount.value);if(!Number.isSafeInteger(n)||n<1){quickCount.value=value(core,'🔢格数');mark('格数请输入正整数。',true);return;}set(core,'🔢格数',n);if(['四格短篇','单幅跨格大场面'].includes(value(core,'🧩分格方式')))set(core,'🧩分格方式','按风格自动');updateSettingsSummary();};
  for(const [input,name] of [[quickWidth,'自定宽度'],[quickHeight,'自定高度']])input.onchange=()=>{const n=Number(input.value);if(!Number.isInteger(n)||n<256||n>8192||n%32){input.value=value(ratioNode,name);mark('尺寸请输入256到8192之间、32的整数倍。',true);return;}set(ratioNode,'比例','自定义宽高');set(ratioNode,name,n);};

  updateSettingsSummary();
  const plan=el('button',{class:'dm-primary dm-wide',text:'分析故事并拆页',onclick:safely(async()=>{await start({operation:state?.status==='writing'||sourceMode.value==='novel'&&state?.status!=='novel_ready'?'novel':'plan',chapters:Number(chapters.value)});})});
  const planBox=el('section',{class:'dm-plan'},el('div',{class:'dm-step-title',text:'③ 拆解并检查分镜'}),el('div',{class:'dm-note',text:'先完成上面的创作参数。AI根据完整剧情安排总页数，拆页后可逐页、逐格修改提示词。此步只规划，不生成图片。'}),plan);sourceCol.append(planBox);
  setupBody.append(el('button',{class:'dm-step-next',text:'下一步：选择画风、分格与尺寸',onclick:()=>goStep(2)}));
  const generateBox=el('section');sourceCol.append(generateBox);
  generateBox.append(el('div',{class:'dm-step-title',text:'④ 选择数量，开始生成'}));
  const kind=accessibleField('生成什么',el('select',{},el('option',{value:'漫画页',text:'漫画页面'}),el('option',{value:'角色设定',text:'角色设定（建议先生成）'})),generateBox);
  const mode=accessibleField('这次生成范围',el('select',{},el('option',{value:'next',text:'接着生成未完成页'}),el('option',{value:'range',text:'指定起始页与数量'}),el('option',{value:'all',text:'整本任务 · 全部未完成页'})),generateBox);
  const rangeRow=el('div',{class:'dm-mini-grid',style:'grid-template-columns:1fr 1fr'}),from=el('input',{type:'number',min:1,value:1}),count=el('input',{type:'number',min:1,value:1}),fromWrap=el('div'),countWrap=el('div');accessibleField('从第几页开始',from,fromWrap);accessibleField('本次生成几页',count,countWrap);rangeRow.append(fromWrap,countWrap);generateBox.append(rangeRow);
  const rerender=el('input',{type:'checkbox'}),rerenderRow=el('label',{},rerender,' 包含已完成页，保留旧版本');generateBox.append(rerenderRow);
  const autoExport=el('input',{type:'checkbox',checked:true}),autoExportRow=el('label',{},autoExport,' 整本完成后自动导出 PDF＋ZIP');generateBox.append(autoExportRow);
  const autoCharacters=el('input',{type:'checkbox',checked:true}),autoCharactersRow=el('label',{},autoCharacters,' 出漫画前自动补齐角色参考');generateBox.append(autoCharactersRow);
  const autoReview=el('input',{type:'checkbox',checked:true}),autoReviewRow=el('label',{},autoReview,' 每页生成后自动检查人物、道具与对白');generateBox.append(autoReviewRow);
  const pauseIssue=el('input',{type:'checkbox'}),pauseIssueRow=el('label',{},pauseIssue,' AI发现明显问题时先暂停');generateBox.append(pauseIssueRow);
  const generate=el('button' ,{class:'dm-primary dm-wide',text:'开始生成',onclick:safely(()=>start({operation:'generate',kind:kind.value,mode:mode.value,start:Number(from.value),count:Number(count.value),rerender:rerender.checked,prepare_characters:autoCharacters.checked,auto_review:autoReview.checked,pause_on_issue:pauseIssue.checked,export_formats:mode.value==='all'&&kind.value==='漫画页'&&autoExport.checked?['pdf','zip']:[]}))});
  const pause=el('button',{text:'本步结束后暂停',onclick:safely(async()=>{await request('stop',{project:key.value});mark('已请求暂停；当前章节或当前图片完成后停止，已完成内容保留。');})});
  generateBox.append(el('div',{class:'dm-row'},generate,pause),el('div',{class:'dm-note',text:'种子自动保持。可先出1页，满意后再选整本任务。关闭工作台不停止后台任务。'}));
  const regionNode=app.graph._nodes.find(n=>n.comfyClass==='DapaoMangaRegionLatent');
  if(regionNode){
    const regionAdvanced=el('details',{},el('summary',{text:'局部重绘设置'}));
    const limit=accessibleField('底图长边上限（像素）',el('input',{type:'number',min:512,max:8192,step:32,value:value(regionNode,'max_input_long_edge')}),regionAdvanced);
    limit.onchange=()=>{const n=Number(limit.value);if(!Number.isInteger(n)||n<512||n>8192||n%32){limit.value=value(regionNode,'max_input_long_edge');mark('长边上限请输入512到8192之间、32的整数倍。',true);return;}set(regionNode,'max_input_long_edge',n);};
    regionAdvanced.append(el('div',{class:'dm-note',text:'默认2048。超过上限时等比缩小底图，调高会增加显存需求。'}));generateBox.append(regionAdvanced);
  }
  const sampling=el('details',{open:true},el('summary',{text:'采样参数与模型'})),sampleGrid=el('div',{class:'dm-params-grid'});sampling.append(sampleGrid);generateBox.append(sampling);
  const sampler=app.graph._nodes.find(n=>n.comfyClass==='KSampler'),modelSwitch=app.graph._nodes.find(n=>n.comfyClass==='DapaoComicModelSwitch');
  for(const [label,owner,name,min,max] of [['采样步数',sampler,'steps',1,10000],['CFG',sampler,'cfg',0,100]])if(owner){const box=el('div');sampleGrid.append(box);const field=accessibleField(label,el('input',{type:'number',min,max,step:name==='cfg'?.1:1,value:value(owner,name)}),box);field.onchange=()=>{const n=Number(field.value);if(!Number.isFinite(n)||n<min||n>max||(name==='steps'&&!Number.isInteger(n))){field.value=value(owner,name);mark(label+'超出范围。',true);return;}set(owner,name,n);};}
  if(sampler)for(const [label,name] of [['采样器','sampler_name'],['调度器','scheduler']]){const w=widget(sampler,name),choices=typeof w?.options?.values==='function'?w.options.values():w?.options?.values;if(Array.isArray(choices)){const field=accessibleField(label,el('select',{},...choices.map(v=>el('option',{value:v,text:v}))),sampling);field.value=w.value;field.onchange=()=>set(sampler,name,field.value);}}
  if(modelSwitch){const w=widget(modelSwitch,'模式'),choices=typeof w?.options?.values==='function'?w.options.values():w?.options?.values;if(Array.isArray(choices)){const field=accessibleField('绘图模型模式',el('select',{},...choices.map(v=>el('option',{value:v,text:v}))),sampling);field.value=w.value;field.onchange=()=>set(modelSwitch,'模式',field.value);}}
  const runSeed=accessibleField('作品种子（各页按作品派生）',el('input',{type:'number',min:0,max:4294967295,value:seed.value,readOnly:!!state}),sampling);
  runSeed.onchange=()=>{seed.value=runSeed.value;sourceDirty=true;sync();};
  const reviewBox=el('section');sourceCol.append(reviewBox);reviewBox.append(el('div',{class:'dm-step-title',text:'⑤ 精修与校稿'}));
  const reviewAll=el('button',{text:'AI 检查待校稿页',onclick:safely(async()=>{if(dirty)throw Error('请先保存修改，并生成当前版本后再校稿。');await start({operation:'review'});})});
  reviewBox.append(el('div',{class:'dm-row'},reviewAll,el('button',{text:'下一处待处理',onclick:()=>nextQuality()})),el('div',{class:'dm-note',text:'AI初检会比较人物参考、前页和分镜。提示需要核实，不会自动重绘或替你确认。'}));
  const exportBox=el('section'),exportList=el('div',{class:'dm-export-list'}),partial=el('input',{type:'checkbox'});sourceCol.append(exportBox);exportBox.append(el('div',{class:'dm-step-title',text:'导出整本漫画'}),el('label',{},partial,' 仅导出已完成页（允许不完整）'));
  const exportEdition=accessibleField('导出版本',el('select',{},el('option',{value:'proof',text:'检查稿 · 允许待校稿'}),el('option',{value:'confirmed',text:'确认稿 · 要求逐页已确认'})),exportBox);
  async function doExport(formats){mark('正在按页码导出…');const j=await request('export',{project:key.value,formats,partial:partial.checked,require_confirmed:exportEdition.value==='confirmed'});mark(`已导出${j.export.page_count}页${j.export.edition==='confirmed'?'确认稿':'检查稿'}${j.export.complete?'':'（部分页面）'}。`);await refresh();}
  exportBox.append(el('div',{class:'dm-row'},el('button',{text:'导出 PDF',onclick:safely(()=>doExport(['pdf']))}),el('button',{text:'打包 ZIP',onclick:safely(()=>doExport(['zip']))})),exportList);
  // One task per screen. Existing controls retain their node bindings and persistence.
  shell.classList.add('dm-wizard');
  const guide=el('nav',{class:'dm-guide','aria-label':'创作步骤'}),guideNav=el('div',{class:'dm-guide-nav'}),guideHelp=el('div',{class:'dm-guide-help'});
  guide.append(el('div',{class:'dm-rail-heading',text:'创作流程'}),guideNav,el('div',{class:'dm-rail-note',text:'先完成故事与设置，再开始出图。\n每一步都可以返回查看。'}));
  const stageHeading=el('h2',{tabIndex:-1}),stageNumber=el('div',{class:'dm-eyebrow'}),stageHeader=el('header',{class:'dm-stage-head'},stageNumber,stageHeading,guideHelp);
  const body=shell.querySelector('.dm-body');
  const footerHint=el('div',{class:'dm-footer-hint'}),backButton=el('button',{text:'上一步',onclick:()=>goStep(guideStep-1)}),nextButton=el('button',{class:'dm-primary',onclick:safely(async()=>{
    if(guideStep===1){if(!source.value.trim()&&!value(node,'source_file')){mark('请先上传小说或填写故事创意。',true);source.focus();return;}goStep(2);}
    else if(guideStep===2)goStep(3);
    else if(guideStep===3){if(state?.status==='ready')goStep(4);else plan.click();}
    else if(guideStep===4)generate.click();
    else if(guideStep===5)await doExport(['pdf']);
  })});
  const stageFooter=el('footer',{class:'dm-stage-footer'},footerHint,el('div',{class:'dm-row'},backButton,nextButton));
  const stage=el('section',{class:'dm-stage'},stageHeader,body,stageFooter),workspace=el('div',{class:'dm-workspace'},guide,stage);shell.append(workspace);
  const guideButtons=[];
  const steps=[['故事来源','上传小说 / 粘贴剧情 / 一句话创作'],['创作设置','画风、分格、尺寸与参考图'],['分镜确认','检查每页剧情与每格提示词'],['生成漫画','选择本次页数与生成参数'],['精修与导出','局部调整、校稿、导出整本']];
  steps.forEach(([label,description],i)=>{const b=el('button',{'aria-label':`${i+1}. ${label}`,onclick:()=>goStep(i+1)},el('span',{class:'dm-step-number',text:String(i+1)}),el('span',{},el('strong',{text:label}),el('small',{text:description})));guideButtons.push(b);guideNav.append(b);});
  const paramAside=el('aside',{class:'dm-param-aside'},el('h3',{text:'画幅与格数'}),quickSize.previousElementSibling,quickSize,quickGrid,bookNote,copyVersion,settingsSummary);
  parameterPanel.replaceChildren(settingsDock,paramAside);
  const storyModes=el('div',{class:'dm-story-modes'}),storyButtons=[];
  for(const [id,label,description]of [['upload','上传小说文件','已有 TXT、DOCX 或 EPUB'],['text','粘贴一段剧情','短故事、章节、已有剧本'],['novel','一句话创作','先补全小说，再拆解漫画']]){const b=el('button',{'aria-label':label,onclick:()=>{sourceMode.value=id;sourceMode.onchange();updateWizard();}},el('strong',{text:label}),el('span',{text:description}));b.dataset.mode=id;storyModes.append(b);storyButtons.push(b);}
  sourceMode.previousElementSibling.hidden=true;sourceMode.hidden=true;setupBody.prepend(storyModes);setupBody.insertBefore(uploadRow,source.previousElementSibling);
  const sourceNext=setupBody.querySelector('.dm-step-next');if(sourceNext)sourceNext.hidden=true;
  const generateActionRow=generate.parentElement;generateActionRow.hidden=true;
  const scope=el('section',{class:'dm-generation-scope'},el('h3',{text:'本次生成安排'}));
  const otherSettings=el('section',{class:'dm-generation-settings'},el('h3',{text:'画面生成参数'}));
  for(const child of [...generateBox.children]){if(child===sampling||child.tagName==='DETAILS')otherSettings.append(child);else scope.append(child);}
  generateBox.append(scope,otherSettings);generateBox.classList.add('dm-generation-form');
  const planningSummary=el('div',{class:'dm-planning-summary'});planBox.append(planningSummary);plan.hidden=true;
  const pauseOnTop=el('div',{class:'dm-pause-top'},pause);progress.root.append(pauseOnTop);
  let guideStep=0,plannedGenerationCount=null;
  function goStep(step){
    closeComicPicker();guideStep=Math.max(1,Math.min(5,step));shell.dataset.step=String(guideStep);
    guideButtons.forEach((b,i)=>b.setAttribute('aria-current',i+1===guideStep?'step':'false'));
    setup.open=true;sourceCol.scrollTop=0;if(!busy)mark(`第 ${guideStep} 步 · ${steps[guideStep-1][0]}`);
    if(guideStep===2&&!settingsDock.firstChild)openSettings(0,true);
    updateWizard();
  }
  function updateWizard(){
    if(!guideStep)return;
    const pages=state?.pages?.length||0,done=state?.pages?.filter(p=>p.output&&p.rendered_rev===p.rev).length||0;
    stageNumber.textContent=`STEP 0${guideStep} / 05`;
    stageHeading.textContent=['先准备一个故事','选择这本漫画的创作方式','确认故事如何变成分镜','设置本次生成任务','精修页面，导出整本漫画'][guideStep-1];
    guideHelp.textContent=[
      '有小说就上传文件；有剧情就直接粘贴；只有想法，可以先让AI写成小说。',
      '先选画风和叙事方式，再确定画幅、格数和参考图。选项可悬浮查看效果。',
      pages?`已规划 ${pages} 页。选择页面检查剧情；每格可用中文修改，也可单独AI润色。`:'核对创作设置后，AI会按完整剧情拆页。这一步只规划分镜，不生成图片。',
      '可以先生成1页试效果，也可以指定页码与数量，或逐页完成整本。核对参数后再开始。',
      '选中页面进入可视化分区编辑；完成调整后，可按顺序导出PDF或ZIP。'
    ][guideStep-1];
    setup.hidden=guideStep!==1;parameterPanel.hidden=guideStep!==2;planBox.hidden=guideStep!==3||pages>0;
    generateBox.hidden=guideStep!==4;reviewBox.hidden=exportBox.hidden=guideStep!==5;
    const novelStage=guideStep===3&&!!state?.novel&&!pages;sourceCol.hidden=(guideStep===3&&pages>0);listCol.hidden=!((guideStep===3&&pages>0)||guideStep===5);detail.hidden=!((guideStep===3&&pages>0)||novelStage||guideStep===5);
    body.classList.toggle('dm-editor-stage',!detail.hidden);body.classList.toggle('dm-editor-only',sourceCol.hidden);
    const emptyUpload=sourceMode.value==='upload'&&!value(node,'source_file')&&!state;source.hidden=emptyUpload;source.previousElementSibling.hidden=emptyUpload;uploadRow.classList.toggle('dm-upload-empty',emptyUpload);
    storyButtons.forEach(b=>{b.classList.toggle('selected',b.dataset.mode===sourceMode.value);b.disabled=busy||sourceMode.disabled;});
    nextButton.textContent=guideStep===1?'下一步：选择创作设置':guideStep===2?'下一步：确认分镜规划':guideStep===3?(state?.status==='ready'?'下一步：设置生成任务':plan.textContent):guideStep===4?'确认参数，开始生成':'导出 PDF';
    const exportReady=done>0&&(partial.checked||done===pages)&&(exportEdition.value!=='confirmed'||(state?.quality_counts?.confirmed||0)>=done);
    exportBox.querySelectorAll('button').forEach(b=>b.disabled=busy||!exportReady);
    backButton.disabled=guideStep===1;nextButton.disabled=busy||loadingProject||(guideStep===4&&(state?.status!=='ready'||plannedGenerationCount===0))||(guideStep===5&&!exportReady);
    footerHint.textContent=guideStep<3?'准备阶段 · 尚未提交AI任务':guideStep===3?(pages?'检查好分镜，再进入生成步骤。':'仅分析与规划，不会自动出图。'):guideStep===4?(pages?(plannedGenerationCount===0?'当前范围没有待生成内容，可换范围或勾选包含已完成页。':'核对摘要后，点击右侧按钮才会开始生成。'):'请先在第3步完成分镜规划。'):(done?(!partial.checked&&done<pages?`当前完成 ${done}/${pages} 页。生成完整本后导出，或勾选仅导出已完成页。`:exportEdition.value==='confirmed'&&!exportReady?'确认稿要求逐页确认；也可选择检查稿导出。':`将导出 ${done} 页${done<pages?'部分':'完整'}漫画。`):'还没有当前版本图片，请先完成第4步。');
    progress.root.classList.toggle('dm-progress-idle',!busy);
    planningSummary.textContent=`故事开头：${source.value.trim().slice(0,180)}${source.value.length>180?'…':''}\n\n${settingsSummary.textContent}\n画幅：${quickWidth.value} × ${quickHeight.value} 像素\n${sourceMode.value==='novel'?'先写完整小说，确认正文后再拆页。':'总页数由实际剧情决定，不固定为5页。'}`;
  }
  const runSummary=el('div',{class:'dm-run-summary','aria-label':'本次生成参数摘要'});
  scope.insertBefore(runSummary,generateActionRow);
  function updateRunSummary(){
    const unit=kind.value==='角色设定'?'个角色':'页';const countLabel=mode.value==='all'?'全部未完成':mode.value==='range'?`从第 ${from.value} ${unit}起，${count.value} ${unit}`:`接着生成 ${count.value} ${unit}`;
    const fixed=Number(value(core,'🔢格数'));
    const panelLabel=fixed>0?`每页 ${fixed} 格`:'每页格数由AI按剧情安排';
    runSummary.textContent=`本次：${kind.value} · ${countLabel}${rerender.checked&&mode.value!=='next'?'（包含已完成项）':''}。${quickWidth.value} × ${quickHeight.value} 像素 · ${panelLabel} · ${value(sampler,'steps')} 步 · CFG ${value(sampler,'cfg')}。${value(modelSwitch,'模式')||''}。`;
    plannedGenerationCount=null;
    if(state?.status==='ready'){
      const items=kind.value==='角色设定'?state.characters:state.pages;
      const wanted=Number(count.value),begin=Number(from.value);
      if(Number.isSafeInteger(wanted)&&wanted>0&&Number.isSafeInteger(begin)&&begin>0){
        const candidates=mode.value==='all'?items:mode.value==='range'?items.slice(begin-1,begin-1+wanted):items.filter(x=>x.rendered_rev!==x.rev).slice(0,wanted);
        const selected=rerender.checked&&mode.value!=='next'?candidates:candidates.filter(x=>x.rendered_rev!==x.rev);
        plannedGenerationCount=selected.length;
        runSummary.textContent+=` 预计实际生成 ${selected.length} ${unit}${candidates.length>selected.length?`，跳过已完成的 ${candidates.length-selected.length} ${unit}`:''}。`;
      }
    }
    if(!state?.pages?.length)runSummary.textContent+=' 请先完成第③步的分镜规划。';
    for(const n of generateBox.querySelectorAll('input,select'))n.disabled=busy;pauseIssue.disabled=busy||!autoReview.checked;
    if(!guideStep)goStep(state?.pages?.length?3:1);else updateWizard();
  }
  for(const n of [kind,mode,from,count,rerender])n.addEventListener('change',updateRunSummary);
  for(const n of [partial,exportEdition])n.addEventListener('change',updateWizard);sampling.addEventListener('change',updateRunSummary);
  function ranges(){
    updateRunSummary();
    const characters=kind.value==='角色设定';
    fromWrap.querySelector('label').textContent=characters?'从第几个角色开始':'从第几页开始';
    countWrap.querySelector('label').textContent=characters?'本次生成几个角色':'本次生成几页';
    mode.options[0].textContent=characters?'接着生成未完成角色':'接着生成未完成页';
    mode.options[1].textContent=characters?'指定起始角色与数量':'指定起始页与数量';
    mode.options[2].textContent=characters?'全部未完成角色':'整本任务 · 全部未完成页';
    rerenderRow.lastChild.textContent=characters?' 包含已完成角色，保留旧版本':' 包含已完成页，保留旧版本';
    from.parentElement.hidden=mode.value!=='range';count.parentElement.hidden=mode.value==='all';rerenderRow.hidden=mode.value==='next';autoExportRow.hidden=mode.value!=='all'||characters;autoCharactersRow.hidden=characters;autoReviewRow.hidden=pauseIssueRow.hidden=characters;pauseIssue.disabled=!autoReview.checked;generate.textContent=mode.value==='all'?(characters?'生成全部未完成角色':'按参数生成整本未完成页'):'按本次参数开始生成';
  }
  mode.onchange=ranges;kind.onchange=ranges;
  async function start(extra){
    if(submitting||busy)throw Error('任务正在提交或执行，请等待当前任务完成。');
    if(loadingProject)throw Error('作品正在读取，请稍候。');
    if(dirty)throw Error('请先保存当前分格修改，再生成。');
    if(extra.operation==='generate'){
      if(state?.status!=='ready')throw Error('请先在第3步完成分镜规划。');
      const items=extra.kind==='角色设定'?state.characters:state.pages;
      if(!Number.isSafeInteger(Number(extra.count))||Number(extra.count)<1)throw Error('本次生成数量请输入大于0的整数。');
      if(extra.mode==='range'&&(!Number.isSafeInteger(Number(extra.start))||Number(extra.start)<1||Number(extra.start)>items.length))throw Error(`起始序号请输入1到${items.length}之间的整数。`);
    }
    if(extra.region_panel){const page=state?.pages?.[Number(extra.start)-1];if(page?.whole_page_dirty||(page?.dirty_panels||[]).some(i=>i!==Number(extra.region_panel)-1))throw Error('其他区域或布局也有修改，请先整页重绘，再单独修这一块。已保存的修改不会丢失。');}
    if(!Number.isSafeInteger(Number(seed.value))||Number(seed.value)<0||Number(seed.value)>4294967295)throw Error('作品种子应为0到4294967295之间的整数。');
    if(!state&&!source.value.trim()&&!value(node,'source_file'))throw Error('请上传小说文件或输入故事内容。');
    if(extra.operation==='novel'&&(!Number.isInteger(Number(chapters.value))||Number(chapters.value)<1||Number(chapters.value)>36))throw Error('小说章节数请输入1到36之间的整数。');
    submitting=true;busy=true;progress.root.classList.remove('dm-progress-idle');progress.submitting();updateWizard();mark('正在提交任务，请勿重复点击…');generate.disabled=plan.disabled=true;
    let submissionError=null;
    try{
    sync();set(node,'novel_chapters',Number(chapters.value)||3);const graph=await app.graphToPrompt();
    if(value(node,'source_file'))graph.output[String(node.id)].inputs.source='';
    if(extra.operation==='novel'&&state?.novel)graph.output[String(node.id)].inputs.source=state.novel.idea;
    const generationDefaults=extra.operation==='generate'&&extra.kind!=='角色设定'?{auto_review:autoReview.checked,pause_on_issue:pauseIssue.checked}:{};
    const job=await request('start',{project:key.value,graph:graph.output,client_id:api.clientId||'',...generationDefaults,...extra});sourceDirty=false;busy=true;renderDetail();mark('任务已提交。已完成的章节与图片会逐步保存。');await refresh();return job;
    }catch(e){submissionError=e;throw e;}finally{submitting=false;await refresh().catch(e=>progress.error(e.message));if(submissionError){progress.error(submissionError.message||String(submissionError));mark(submissionError.message||String(submissionError),true);}}
  }
  async function saveItem(collection,index,rev,patch){detail.inert=true;try{const j=await request('edit',{project:key.value,collection,index,rev,patch});state=j.project;dirty=false;lastList='';renderList();renderDetail();mark(collection==='visual_bible'?'固定外观已保存，相关页面已标为待更新。':'已保存修改，可整页重绘或只替换选中区域。');return state;}finally{detail.inert=false;}}
  function qstate(item){return item.quality||{state:!item.output?'not_generated':item.rendered_rev!==item.rev?'stale':'unreviewed',label:!item.output?'待生成':item.rendered_rev!==item.rev?'待重绘':'已生成 · 待校稿',issues:[]};}
  function nextQuality(){const pages=state?.pages||[];const pending=pages.map((p,i)=>({p,i})).filter(({p})=>p.output&&qstate(p).state!=='confirmed');if(!pending.length){mark('当前已生成页面均已确认，或尚未生成。');return;}const next=pending.find(x=>x.i>selection.index)||pending[0];qualityFilter='all';choose('pages',next.i);}
  async function setReviewDecision(item,index,decision){if(dirty)throw Error('请先保存修改，并生成当前版本后再确认。');const j=await request('review-decision',{project:key.value,index,stamp:qstate(item).stamp,state:decision});state=j.project;lastList='';renderList();renderDetail();renderExports();mark(decision==='confirmed'?'已确认当前图片版本。修改或重绘后需要重新校稿。':decision==='needs_changes'?'已标记此页需要修改。':'已撤回确认，页面回到待校稿。');}
  function showQuality(item,index){
    const q=qstate(item),current=item.output&&item.rendered_rev===item.rev;
    const box=el('details',{class:'dm-quality dm-postrender',open:q.state==='needs_changes'},el('summary',{text:'校稿：'+q.label+(q.issues.length?` · ${q.issues.length}项`: '')}));
    box.append(el('div',{class:'dm-note',text:q.audit?.summary||'这张图已生成。检查人物、剧情状态与对白后再确认；AI检查只提供辅助意见。'}));
    box.append(el('div',{class:'dm-row'},el('button',{text:'AI 检查这一页',disabled:busy||!current,onclick:safely(async()=>{if(dirty)throw Error('请先保存修改并重绘，再检查成图。');await start({operation:'review',page:index+1});})}),el('button',{class:'dm-primary',text:q.state==='confirmed'?'撤回确认':'我已检查，确认此页',disabled:!current,onclick:safely(()=>setReviewDecision(item,index,q.state==='confirmed'?'unreviewed':'confirmed'))}),el('button',{text:'标记需修改',disabled:!current,onclick:safely(()=>setReviewDecision(item,index,'needs_changes'))})));
    for(const [n,issue] of q.issues.entries()){
      const row=el('div',{class:'dm-help',style:'margin:8px 0;border-left:3px solid '+(issue.severity==='major'?'#e6ad70':'#5aa8b5')},el('strong',{text:`${issue.panel?'第'+issue.panel+'格':'整页'} · ${issue.category} · ${issue.severity==='major'?'优先核查':'细节建议'}`}),el('p',{text:'观察：'+issue.evidence}),el('p',{text:'依据：'+issue.expected}),el('p',{text:'建议：'+issue.suggestion}));
      if(issue.panel>0)row.append(el('button',{text:'定位此格并填入精修建议',onclick:safely(async()=>{if(dirty)throw Error('请先保存当前修改。');selectedPanel=issue.panel-1;refineDrafts[key.value+':'+item.id+':'+selectedPanel]=issue.suggestion;renderDetail();const card=detail.querySelectorAll('details.dm-panel')[selectedPanel];if(card){card.open=true;card.scrollIntoView({block:'center'});}mark('建议已填入此格的AI润色输入框，尚未修改提示词或重新出图。');})}));box.append(row);
    }
    for(const uncertain of q.audit?.uncertain_checks||[])box.append(el('div',{class:'dm-note',text:'需要人工核实：'+uncertain}));
    detail.append(box);
  }
  function renderExports(){exportList.replaceChildren();const latest=state?.exports?.at(-1);if(latest){const done=(state.pages||[]).filter(p=>p.output&&p.rendered_rev===p.rev);const current=done.length===latest.page_count&&(latest.pages||[]).every(entry=>done.some(p=>p.id===entry.id&&p.rev===entry.rev&&p.current_image_sha256===entry.sha256));exportList.append(el('div',{class:'dm-note',text:`最近导出：${latest.page_count}页 · ${latest.complete?'完整':'部分'}漫画 · ${latest.edition==='confirmed'?'确认稿':latest.edition==='proof'?'检查稿':'旧版导出（未记录校稿状态）'}${current?'':' · 页面已有更新，请重新导出'}`}));for(const f of latest.files)exportList.append(el('a',{href:api.apiURL('/dapao/manga/download/'+encodeURIComponent(key.value)+'/'+f.filename),download:f.filename,text:(current?'下载 ':'下载上次版本 ')+f.filename.split('.').at(-1).toUpperCase()}));}else exportList.textContent='生成后按页码顺序导出，单页原图也可在右侧打开。';}
  function renderList(){
    const previousScroll=listCol.scrollTop;
    listCol.replaceChildren();
    if(!state){listCol.append(el('div',{class:'dm-empty',text:'① 准备故事与参考\n② 生成角色与漫画\n③ 校稿确认\n④ 导出完整漫画'}));return;}
    listCol.append(el('strong',{text:state.title}),el('div',{class:'dm-counts',text:`${state.pages.length}页 · ${state.characters.length}名角色`}));
    const generated=state.pages.filter(p=>p.output&&p.rendered_rev===p.rev).length;listCol.append(el('div',{class:'dm-help',text:state.status==='planning'?'正在拆解与核对分镜，完成后即可生成；当前进度会自动保存。':!generated?'下一步：先生成1页，检查角色与画风，再继续整本。':generated<state.pages.length?'下一步：检查已出页面，确认风格后继续未完成页。':state.quality_counts?.confirmed===state.pages.length?'下一步：全部页面已确认，可导出确认稿。':'下一步：逐页校稿并确认；需要提前查看整本时可导出检查稿。'}));
    const tabs=el('div',{class:'dm-tabs',role:'tablist',style:'flex-wrap:wrap'});for(const [col,name] of [['pages','漫画页'],['characters','角色'],['visual_bible','道具场景']]){if(col==='visual_bible'&&!state[col]?.length)continue;tabs.append(el('button',{text:`${name} ${state[col].length}`,role:'tab','aria-selected':String(selection.collection===col),class:selection.collection===col?'dm-primary':'',onclick:()=>choose(col,0)}));}listCol.append(tabs);
    if(selection.collection==='pages'){
      const counts=state.quality_counts||{};listCol.append(el('div',{class:'dm-note',text:`已确认 ${counts.confirmed||0} · 需处理 ${(counts.needs_changes||0)+(counts.stale||0)} · 待校稿 ${(counts.unreviewed||0)+(counts.needs_review||0)+(counts.ai_clear||0)}`}));
      const filter=el('select',{'aria-label':'按校稿状态筛选',onchange:()=>{qualityFilter=filter.value;renderList();}},...[["all","全部页面"],["pending","待校稿"],["issues","需修改／待重绘"],["confirmed","已确认"]].map(([v,t])=>el('option',{value:v,text:t})));filter.value=qualityFilter;listCol.append(filter);
    }
    if(selection.collection==='pages'&&state.pages.length>10){const jump=el('input',{type:'number',min:1,max:state.pages.length,value:selection.index+1,'aria-label':'跳转页码',style:'width:75px'});listCol.append(el('div',{class:'dm-row'},jump,el('button',{text:'跳到该页',onclick:()=>choose('pages',Math.min(state.pages.length,Math.max(1,Number(jump.value)))-1)})));}
    if(state.status==='writing'||state.status==='novel_ready')listCol.append(el('div',{class:'dm-help',text:`小说正文：${state.novel?.chapters.length||0}/${state.novel?.count||0}章。${state.status==='novel_ready'?'确认右侧正文后再拆成漫画。':'每章完成就会保存，可暂停后续写。'}`}));
    let shown=0;state[selection.collection].forEach((item,index)=>{
      if(selection.collection==='pages'){const qs=qstate(item).state;if(qualityFilter==='pending'&&!['unreviewed','needs_review','ai_clear'].includes(qs)||qualityFilter==='issues'&&!['needs_changes','stale'].includes(qs)||qualityFilter==='confirmed'&&qs!=='confirmed')return;}shown++;
      const button=el('button',{class:'dm-entry'+(selection.index===index?' selected':''),'aria-current':selection.index===index?'true':'false',onclick:()=>choose(selection.collection,index)});
      if(item.output)button.append(el('img',{src:imageUrl(item.output),loading:'lazy',alt:''}));
      button.append(el('div',{},el('div',{text:`${index+1}. ${item.title||item.name}`}),el('div',{class:'dm-small',text:selection.collection==='visual_bible'?`${item.kind} · 外观已锁定`:`${selection.collection==='pages'?qstate(item).label:item.rendered_rev===item.rev?'已生成':item.history?.length?'待更新':'待生成'}${item.reference?' · 参考已锁定':''}`})));listCol.append(button);
    });
    if(!shown&&state.pages.length)listCol.append(el('div',{class:'dm-empty',text:'当前筛选下没有页面。'}));
    listCol.scrollTop=previousScroll;
  }
  function choose(collection,index){if(pendingSave){mark('正在保存，请完成后再切换。');return;}if(dirty&&!confirm('当前分格尚未保存，切换会丢失修改。继续吗？'))return;dirty=false;selection={collection,index};selectedPanel=0;regionRect=null;renderList();renderDetail();detail.scrollTop=0;}
  function renderDetail(){
    buildDetail();
    if(!busy||!state)return;
    detail.prepend(el('div',{class:'dm-note',role:'status',text:'当前作品正在处理，可查看已保存的分镜与图片。任务结束后即可修改；需要调整时，可先暂停任务。'}));
    detail.querySelectorAll('textarea,input').forEach(input=>{if(input.type==='checkbox'||input.type==='number')input.disabled=true;else input.readOnly=true;});
    detail.querySelectorAll('select').forEach(select=>{if(select.getAttribute('aria-label')!=='选择要修改的分格')select.disabled=true;});
    detail.querySelectorAll('button').forEach(button=>{if(!/^(定位到这一格|选择第\d+格|重新加载预览)$/.test(button.getAttribute('aria-label')||button.textContent.trim()))button.disabled=true;});
  }
  function buildDetail(){
    detail.replaceChildren();saveCurrent=null;
    if(!state){detail.append(el('div',{class:'dm-empty'},el('h2',{text:'从一个故事开始'}),el('p',{text:'上传完整小说、粘贴剧情，或让AI把一句话写成小说。'}),el('p',{text:'先在左侧点选整本风格与参考，再开始分析。'})));return;}
    if((state.status==='writing'||state.status==='novel_ready')&&state.novel){
      detail.append(el('h2',{text:state.title}),el('div',{class:'dm-help',text:state.status==='novel_ready'?'完整小说已生成。可以检查或修改正文，再点击左侧“确认正文，开始拆页”。':'正在逐章创作，已完成章节会自动保存。'}));
      if(state.novel.text){const prose=el('textarea',{value:sourceDirty?source.value:state.novel.text,readOnly:state.status==='writing',style:'min-height:60vh;line-height:1.9','aria-label':'完整小说正文',oninput:()=>{source.value=prose.value;sourceDirty=true;sync();}});detail.append(el('div',{class:'dm-row'},el('a',{href:api.apiURL('/dapao/manga/novel/'+encodeURIComponent(key.value)),download:'novel.txt',text:state.status==='novel_ready'?'下载完整小说 TXT':'下载已完成章节 TXT',onclick:e=>{e.preventDefault();downloadText(prose.value,state.title);}})),prose);}return;
    }
    const {collection,index}=selection,item=state[collection][index];if(!item){detail.append(el('div',{class:'dm-empty',text:'正在分析故事，分镜保存后会显示在这里。'}));return;}
    if(collection==='visual_bible'){
      detail.append(el('h2',{text:item.name}),el('div',{class:'dm-help',text:'整本共用的固定外观。当前剧情决定物件是否损坏、安装或缺失；修改后相关页会标为待更新。生成时会参考已完成页面中的同一道具或场景，帮助保持前后一致。'}));
      const appearance=accessibleField('固定道具／场景外观',el('textarea',{value:item.appearance,style:'min-height:210px',oninput:()=>{dirty=true;mark('固定外观有未保存修改。');}}),detail);
      const aliasBox=el('details',{},el('summary',{text:'高级：名称关联'}),el('div',{class:'dm-note',text:'通常无需修改。分镜使用其他简称时，可补充在这里，使同一物件继续沿用本设定。'}));detail.append(aliasBox);
      const aliases=accessibleField('关联名称（每行一个，可填中英文简称）',el('textarea',{value:(item.aliases||[]).join('\n'),oninput:()=>{dirty=true;mark('固定外观有未保存修改。');}}),aliasBox);
      saveCurrent=()=>{if(!pendingSave)pendingSave=saveItem(collection,index,item.rev||0,{appearance:appearance.value,aliases:aliases.value.split(/\n/).map(v=>v.trim()).filter(Boolean)}).finally(()=>{pendingSave=null;});return pendingSave;};
      detail.append(el('button',{class:'dm-primary',text:'保存固定外观',onclick:safely(saveCurrent)}));return;
    }
    detail.append(el('h2',{text:collection==='pages'?`第 ${index+1} 页 · ${item.title}`:item.name}));
    const draft=structuredClone(item),change=()=>{dirty=true;mark('有未保存的修改。保存后可选择整页重绘或区域替换。');};
    const patch=()=>collection==='pages'?{title:draft.title,summary:draft.summary,prompt:draft.prompt,panels:draft.panels,seed:Number(draft.seed)}:{name:draft.name,appearance:draft.appearance,seed:Number(draft.seed)};
    saveCurrent=()=>{if(!pendingSave)pendingSave=saveItem(collection,index,item.rev,patch()).finally(()=>{pendingSave=null;});return pendingSave;};
    if(collection==='pages'&&item.output)showQuality(item,index);
    if(collection==='pages')detail.append(el('button',{class:'dm-primary',text:'可视化分区编辑',disabled:busy,onclick:safely(async()=>{if(dirty)await saveCurrent();const editingProject=state.id;openRegionEditor({project:state,index,request,start,imageUrl,onChanged:next=>{if(state?.id!==editingProject)return;state=next;dirty=false;lastList='';renderList();renderDetail();renderExports();}});})}));

    const toolbar=el('div',{class:'dm-toolbar dm-row'},el('button',{class:'dm-primary',text:'保存修改',onclick:safely(saveCurrent)}),el('button',{class:'dm-render-action',text:collection==='pages'?'整页生成／重绘':'生成／重绘角色',onclick:safely(async()=>{if(dirty)await saveCurrent();await start({operation:'generate',kind:collection==='pages'?'漫画页':'角色设定',mode:'range',start:index+1,count:1,rerender:true});})}));detail.append(toolbar);
    if(collection==='characters'){
      if(item.output)detail.append(el('a',{href:imageUrl(item.output),target:'_blank'},el('img',{class:'dm-image',src:imageUrl(item.output),alt:item.name})));
      for(const [label,k,multi] of [['角色名称','name',false],['固定外貌与服装','appearance',true],['角色种子','seed',false]]){const input=el(multi?'textarea':'input',{value:draft[k],oninput:()=>{draft[k]=input.value;change();}});accessibleField(label,input,detail);}
      if(item.output)detail.append(el('button',{class:'dm-primary',text:'采用此图，锁定角色参考',onclick:safely(()=>saveItem(collection,index,item.rev,{reference:item.output}))}));
      detail.append(el('div',{class:'dm-help',text:'首张角色图自动作为参考。修改外貌后可以重绘，也可以明确采用当前已满意的图片。只将这个角色出场的漫画页标为待更新，其他页保持。'}));return;
    }
    selectedPanel=Math.min(selectedPanel,draft.panels.length-1);if(!regionRect)regionRect=[...(draft.panels[selectedPanel].bbox||[0,0,1,1])];
    const cards=[],canvas=el('div',{class:'dm-canvas dm-postrender'}),overlay=el('div',{class:'dm-overlay'}),region=el('div',{class:'dm-region'}),boxInputs=[];
    function setRegion(box){regionRect=box.map(v=>Math.max(0,Math.min(1,v)));region.style.cssText=`left:${regionRect[0]*100}%;top:${regionRect[1]*100}%;width:${(regionRect[2]-regionRect[0])*100}%;height:${(regionRect[3]-regionRect[1])*100}%`;boxInputs.forEach((input,i)=>input.value=(regionRect[i]*100).toFixed(1));}
    function pickPanel(i,scroll=false){selectedPanel=i;panelSelect.value=String(i);setRegion(draft.panels[i].bbox||[0,0,1,1]);[...overlay.children].forEach((b,j)=>b.classList.toggle('active',i===j));cards.forEach((c,j)=>c.open=j===i);if(scroll)cards[i]?.scrollIntoView({block:'nearest'});}
    const panelSelect=el('select',{'aria-label':'选择要修改的分格',onchange:()=>pickPanel(Number(panelSelect.value),true)},...draft.panels.map((p,i)=>el('option',{value:String(i),text:`第${i+1}格 · ${(p.note||'分格').slice(0,25)}`})));panelSelect.value=String(selectedPanel);
    let drawing=false,startPoint=null,imageReady=false;
    const drawButton=el('button',{text:'框选实际替换区域',onclick:()=>{if(!imageReady){mark('请等待原图预览加载完成后框选。');return;}drawing=!drawing;canvas.classList.toggle('drawing',drawing);drawButton.textContent=drawing?'拖动框选，完成后再点此退出':'框选实际替换区域';}});
    if(item.output){
      detail.append(el('div',{class:'dm-row dm-postrender'},panelSelect,drawButton,el('a',{href:imageUrl(item.output),target:'_blank',text:'打开／下载原图'})));
      const preview=el('img',{alt:item.title,draggable:false,hidden:true}),loading=el('div',{class:'dm-help',role:'status',style:'line-height:1.6;padding:36px 20px',text:'正在加载当前漫画原图…'}),retry=el('button',{text:'重新加载预览',hidden:true,onclick:()=>{loading.textContent='正在重新加载原图预览…';retry.hidden=true;preview.src=imageUrl(item.output)+'&preview_retry='+Date.now();}});
      overlay.hidden=region.hidden=true;
      preview.onload=()=>{for(const thumb of listCol.querySelectorAll('.dm-entry img')){if(thumb.getAttribute('src')===imageUrl(item.output)&&!thumb.naturalWidth)thumb.src=preview.src;}imageReady=true;preview.hidden=false;loading.hidden=retry.hidden=true;overlay.hidden=region.hidden=false;};
      preview.onerror=()=>{imageReady=false;preview.hidden=true;overlay.hidden=region.hidden=true;loading.hidden=false;loading.textContent='原图预览加载失败，可以重试预览或打开原图；不会重新生成。';retry.hidden=false;};
      canvas.append(loading,retry,preview,overlay,region);detail.append(canvas);preview.src=imageUrl(item.output);
      draft.panels.forEach((p,i)=>{const b=p.bbox||[0,0,1,1];overlay.append(el('button',{title:`选择第${i+1}格`,'aria-label':`选择第${i+1}格`,class:i===selectedPanel?'active':'',style:`left:${b[0]*100}%;top:${b[1]*100}%;width:${(b[2]-b[0])*100}%;height:${(b[3]-b[1])*100}%`,onclick:()=>pickPanel(i,true)},el('span',{text:String(i+1)})));});
      const point=e=>{const b=canvas.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-b.left)/b.width)),Math.max(0,Math.min(1,(e.clientY-b.top)/b.height))];};
      canvas.onpointerdown=e=>{if(!drawing)return;e.preventDefault();startPoint=point(e);canvas.setPointerCapture(e.pointerId);};
      canvas.onpointermove=e=>{if(!startPoint)return;const p=point(e);setRegion([Math.min(p[0],startPoint[0]),Math.min(p[1],startPoint[1]),Math.max(p[0],startPoint[0]),Math.max(p[1],startPoint[1])]);};
      canvas.onpointerup=()=>{if(startPoint){startPoint=null;mark('已框选。只替换黄色虚线框内，框外画面保留。');}};canvas.onpointercancel=()=>{startPoint=null;};
      const regionControls=el('details',{class:'dm-postrender'},el('summary',{text:'微调替换范围（百分比）'})),grid=el('div',{class:'dm-mini-grid'});regionControls.append(grid);['左边','上边','右边','下边'].forEach((name,i)=>{const input=el('input',{type:'number',min:0,max:100,step:.1,onchange:()=>{const next=[...regionRect];next[i]=Number(input.value)/100;setRegion(next);}});boxInputs.push(input);accessibleField(name+' %',input,grid);});detail.append(regionControls);setRegion(regionRect);
      detail.append(el('div',{class:'dm-help dm-postrender',text:'黄色虚线是实际替换范围。AI画出的格线可能与规划位置略有差异，可拖动框选到实际格子内。区域外像素保持，选区内重新生成；跨格内容或斜边需仔细框选。'}));
    }else detail.append(el('div',{class:'dm-help dm-postrender',text:'先生成这一页，之后可在成图上选择分格、框选区域，只替换不满意的部分。'}));
    const summary=el('details',{},el('summary',{text:'本页剧情与全页要求'}));for(const [label,k] of [['页标题','title'],['剧情摘要','summary'],['额外绘制要求','prompt']]){const input=el(k==='title'?'input':'textarea',{value:draft[k]||'',oninput:()=>{draft[k]=input.value;change();}});accessibleField(label,input,summary);}detail.append(summary);
    draft.panels.forEach((p,i)=>{
      const card=el('details',{class:'dm-panel',open:i===selectedPanel},el('summary',{},`第 ${i+1} 格`,el('span',{class:'dm-small',text:p.note||p.prompt.slice(0,70)})));cards.push(card);
      const prompt=el('textarea',{value:p.prompt,oninput:()=>{p.prompt=prompt.value;change();}}),dialogue=el('textarea',{value:p.dialogue,style:'min-height:55px',oninput:()=>{p.dialogue=dialogue.value;change();}});accessibleField('画面提示词（可直接输入中文）',prompt,card);const promptActions=el('div',{class:'dm-prompt-actions'});card.append(promptActions);accessibleField('对白（只填写要印在画面上的文字）',dialogue,card);
      const cast=el('div',{class:'dm-row'});card.append(el('div',{class:'dm-small',text:'这一格的出场角色'}),cast);for(const c of state.characters){const check=el('input',{type:'checkbox',checked:p.characters?.includes(c.id),onchange:()=>{p.characters=check.checked?[...new Set([...(p.characters||[]),c.id])]:(p.characters||[]).filter(id=>id!==c.id);change();}});cast.append(el('label',{},check,c.name));}
      const bubbleOptions=el('details',{},el('summary',{text:'高级：气泡与说话者'})),bubble=el('textarea',{value:p.bubble||'',style:'min-height:60px',placeholder:'例如：一个普通气泡，单一尾巴指向苏禾；或无尾旁白框',oninput:()=>{p.bubble=bubble.value;change();}});accessibleField('气泡形状、位置与说话者',bubble,bubbleOptions);
      const bubblePreset=el('select',{'aria-label':`第${i+1}格气泡快捷选择`},...['自定义','单人讲话','双人对话','旁白','内心独白','无字画面'].map(t=>el('option',{value:t,text:t})));bubblePreset.onchange=()=>{const speaker=(p.characters||[]).map(id=>state.characters.find(c=>c.id===id)?.name).filter(Boolean).join('、')||'实际说话者';const choices={'单人讲话':`一个普通圆形气泡，单一尾巴指向${speaker}中的实际说话者嘴部；文字完整留在格内，留足边距。`,'双人对话':'按阅读顺序分开两个普通气泡，每个气泡仅一条尾巴指向各自说话者，不能混用台词。','旁白':'无尾矩形旁白框，置于格内留白处，不遮住人物与动作。','内心独白':'无尾内心独白框，区别于出声对白，不指向其他人物。','无字画面':'无气泡、无文字；只有画面叙事。'};if(choices[bubblePreset.value]){p.bubble=bubble.value=choices[bubblePreset.value];change();if(bubblePreset.value==='无字画面'&&p.dialogue)mark('已选择无字画面；如需去除台词，请明确清空对白输入框后保存。');}};
      card.append(el('div',{class:'dm-row'},el('span',{class:'dm-small',text:'气泡快捷选择'}),bubblePreset),bubbleOptions);
      const refineKey=key.value+':'+item.id+':'+i;
      const refine=el('textarea',{style:'min-height:85px',value:refineDrafts[refineKey]||'',placeholder:'可留空直接润色；或填写：表情更惊喜，改成近景，保留对白',oninput:()=>{refineDrafts[refineKey]=refine.value;}});const refineOptions=el('details',{},el('summary',{text:'添加修改要求（可选）'}));promptActions.append(refineOptions);accessibleField('修改要求（可留空，直接AI润色）',refine,refineOptions);
      promptActions.prepend(el('div',{class:'dm-row'},el('button',{class:'dm-primary',text:'✨ AI 润色／按要求修改',onclick:safely(async()=>{await saveCurrent();await start({operation:'refine',page:index+1,panel:i+1,instruction:(refine.value.trim()||DEFAULT_REGION_REFINE)+' 用简体中文返回完整画面提示词，保留所有关键动作与原对白。'});})}),el('button',{text:'转为中文',onclick:safely(async()=>{await saveCurrent();await start({operation:'refine',page:index+1,panel:i+1,instruction:'只将本格完整画面提示词忠实翻译为简体中文。保留全部人物、动作、物件、景别、画风和细节，不增删情节，不改对白。'});})}),el('button',{class:'dm-postrender',text:'定位到这一格',onclick:()=>{pickPanel(i);canvas.scrollIntoView({block:'nearest'});}})));
      const positions=el('details',{},el('summary',{text:'高级：分镜布局位置'})),grid=el('div',{class:'dm-mini-grid'});positions.append(grid);['左','上','右','下'].forEach((label,j)=>{const input=el('input',{type:'number',min:0,max:100,step:.1,value:((p.bbox||[0,0,1,1])[j]*100).toFixed(1),onchange:()=>{p.bbox??=[0,0,1,1];p.bbox[j]=Number(input.value)/100;change();}});accessibleField(label+' %',input,grid);});card.append(positions);detail.append(card);
    });
    const regionRequest=el('textarea',{style:'min-height:72px',placeholder:'只改一处时填写，例如：只把气泡中的错字改为“绳索固定！”，保留原气泡；或修正这只手的五根手指。整格重绘可留空。'});
    const regionRequestBox=el('div',{class:'dm-postrender'});detail.append(regionRequestBox);accessibleField('选区修改要求',regionRequest,regionRequestBox);
    detail.append(el('div',{class:'dm-action-bar'},el('button',{class:'dm-primary',text:'保存修改',onclick:safely(saveCurrent)}),el('button',{class:'dm-render-action',text:'仅替换选中区域',disabled:!item.output,onclick:safely(async()=>{if(!imageReady)throw Error('请等待原图预览加载完成后再替换区域。');const panel=selectedPanel+1,box=[...regionRect];if(box[0]>=box[2]||box[1]>=box[3])throw Error('请框选有效的矩形区域。');if(dirty)await saveCurrent();await start({operation:'generate',kind:'漫画页',mode:'range',start:index+1,count:1,rerender:true,region_panel:panel,region_box:box,region_request:regionRequest.value.trim()});})})));
    if(item.history?.length){const history=el('details',{class:'dm-postrender'},el('summary',{text:`历史版本与恢复 · ${item.history.length}次`}));[...item.history].reverse().forEach((h,i)=>{const hi=item.history.length-i-1;history.append(el('div',{class:'dm-row'},el('a',{href:imageUrl(h.files[0]),target:'_blank',text:`版本${hi+1} · ${h.ticket.region?'区域替换':'整页'} · ${new Date(h.at*1000).toLocaleString()}`}),el('button',{text:'恢复图片与分镜',disabled:!h.ticket.page_snapshot,onclick:safely(async()=>{if(dirty)throw Error('请先保存当前修改，再恢复历史。');const j=await request('restore',{project:key.value,index,rev:item.rev,history_index:hi});state=j.project;lastList='';regionRect=null;renderList();renderDetail();mark('已恢复该版本的图片和分镜，后续版本仍保留。');})})));});detail.append(history);}
  }
  async function refresh(){
    if(polling||closed)return;polling=true;
    try{
      const epoch=readEpoch,requested=String(value(node,'project_id'));const j=await request('project/'+encodeURIComponent(requested));if(closed||epoch!==readEpoch||requested!==String(value(node,'project_id')))return;
      const was=state,wasBusy=busy,wasLoading=loadingProject;state=j.project;loadingProject=false;busy=submitting||j.job?.status==='running';if(!submitting)progress.update(j.job);updateRunSummary();if(document.activeElement!==runSeed)runSeed.value=seed.value;runSeed.readOnly=!!state;
      if(!was&&state){source.value=state.status==='novel_ready'?state.novel.text:state.status==='writing'?state.novel.idea:state.source;style.value=state.style||'';density.value=state.panels_per_page||4;seed.value=state.seed;source.scrollTop=0;set(node,'source_file','');sourceMode.value=state.status==='writing'?'novel':'text';if(state.novel)chapters.value=String(state.novel.count);sourceDirty=false;sync();restoreBookSettings();if(wasLoading)guideStep=0;setup.open=state.status!=='ready';uploadName.textContent='已恢复此作品保存的正文与统一设置。';selection={collection:'pages',index:0};selectedPanel=0;regionRect=null;updateSettingsSummary();}
      if(state?.status==='novel_ready'&&was?.status==='writing'){source.value=state.novel.text;sourceMode.value='text';sourceDirty=false;sync();setup.open=true;}
      const done=state?.pages.filter(p=>p.rendered_rev===p.rev).length||0;
      let message=j.job?.phase||'准备故事与参考后开始创作。';if(state?.status==='writing')message+=` · 已保存 ${state.novel.chapters.length}/${state.novel.count} 章`;else if(state?.status==='planning')message+=` · ${state.planning_detail||('已拆 '+state.chunks_done+'/'+state.chunks_total+' 段')}，已保存 ${state.pages.length} 页`;else if(state?.pages.length)message+=` · 漫画 ${done}/${state.pages.length} 页已生成 · 已确认 ${state.quality_counts?.confirmed||0} 页`;
      if(j.job?.error)message+='\n'+j.job.error;if(!dirty)mark(message,j.job?.status==='error',true);
      updateQuickParameters();updateRunSummary();
      generate.disabled=busy||state?.status!=='ready';reviewAll.disabled=busy||!done;pause.disabled=!busy;exportBox.querySelectorAll('button').forEach(b=>b.disabled=busy||!done);modeView();updateWizard();
      const signature=JSON.stringify([state?.updated_at,j.job?.status]);
      if(state?.title&&state.title!==was?.title)await listProjects();
      if(signature!==lastList){lastList=signature;renderList();renderExports();const old=was?.[selection.collection]?.[selection.index],now=state?.[selection.collection]?.[selection.index];if(!dirty&&(!was||wasBusy!==busy||JSON.stringify(old)!==JSON.stringify(now)||state?.novel?.chapters.length!==was?.novel?.chapters.length||state?.status!==was?.status))renderDetail();if(state?.status==='ready'&&was?.status!=='ready'){setup.open=false;await listProjects();}}
      if(wasBusy&&!busy&&j.job?.status==='done'&&j.job.completed?.length&&guideStep===4){
        const collection=kind.value==='角色设定'?'characters':'pages';selection={collection,index:Math.max(0,Number(j.job.completed.at(-1))-1)};selectedPanel=0;regionRect=null;lastList='';goStep(5);renderList();renderDetail();
      }
    }finally{polling=false;}
  }
  autoReview.onchange=()=>{pauseIssue.disabled=!autoReview.checked;};ranges();modeView();renderDetail();const timer=setInterval(()=>refresh().catch(e=>{progress.error(e.message);mark('连接暂时中断，正在尝试恢复。'+e.message,true);}),2000);refresh().then(listProjects).catch(e=>mark(e.message,true));
}

app.registerExtension({name:'dapao.manga.series',async nodeCreated(node){
  if(node.comfyClass!=='DapaoMangaPlanner')return;
  // This custom node is the launcher. Keep native values in place for workflow/API compatibility.
  // Never splice or reorder widgets: old workflows store their values positionally.
  for(const w of node.widgets||[]){
    w.type='dapao-manga-internal';w.computeSize=()=>[0,-4];w.options??={};w.options.hidden=true;
    if(w.element)w.element.hidden=true;
    if(w.inputEl)w.inputEl.hidden=true;
  }
  if(!document.getElementById('dm-launch-style'))document.head.append(el('style',{id:'dm-launch-style',text:`
    .dm-launch{height:100%;box-sizing:border-box;background:#142339;border:2px solid #558dc5;border-radius:14px;padding:22px;color:#edf5ff;font:14px/1.6 system-ui;overflow:auto}
    .dm-launch small{color:#9bcaff;font-weight:700;letter-spacing:1px}.dm-launch h2{font-size:26px;line-height:1.3;margin:8px 0 12px}.dm-launch p{margin:8px 0;color:#c4d5ec}
    .dm-launch button{display:block;width:100%;min-height:62px;margin:18px 0 12px;padding:12px;background:#2465b1;border:1px solid #80baff;border-radius:9px;color:white;font:bold 20px system-ui;cursor:pointer}
    .dm-launch button:hover{background:#307bcf}.dm-launch button:active{background:#1e5796}.dm-launch button:focus-visible{outline:3px solid #b9deff;outline-offset:3px}
    .dm-launch .dm-launch-foot{font-size:12px;color:#9fb6d5;border-top:1px solid #39506e;padding-top:10px}
  `}));
  const root=el('section',{class:'dm-launch','aria-label':'连续漫画主入口'},el('small',{text:'主入口 · 从这里开始'}),el('h2',{text:'连续漫画工作台'}),el('p',{text:'小说、风格、角色参考、生成和精修，全部在一个工作台完成。'}),el('button',{type:'button',text:'打开完整漫画工作台 →',onclick:()=>openStudio(node)}),el('p',{text:'准备故事 → 拆解分镜 → 逐页生成 → 精修与导出'}),el('div',{class:'dm-launch-foot',text:'支持 AI 自由分格、逐格提示词和 PDF / ZIP 整本导出。画布节点负责底层执行，无需逐个设置。'}));
  for(const event of ['pointerdown','keydown','wheel'])root.addEventListener(event,e=>e.stopPropagation());
  const entry=node.addDOMWidget('manga_workbench_entry','manga_workbench_entry',root,{serialize:false,getMinHeight:()=>340,getHeight:()=>340,hideOnZoom:false,hideInPanel:true});
  entry.computeSize=()=>[500,340];
  node.setSize([560,610]);
}});



