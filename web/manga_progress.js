// Observe the same ComfyUI execution events as the canvas; never invent an overall percentage.
export function createMangaProgress(api, app, el) {
  const title=el('strong',{text:'任务进度 · 尚未开始'});
  const detail=el('div',{class:'dm-small',text:'点击生成后，这里显示排队、执行节点和采样步数。'});
  const meter=el('progress',{max:100,value:0,'aria-label':'当前执行节点进度'});
  const totals=el('div',{class:'dm-small'});
  const root=el('section',{class:'dm-job-progress','aria-label':'任务进度'},title,detail,meter,totals);
  let job=null, submitting=false, connectionError='', queueLabel='', epoch=0;
  const events=new Map();
  function record(pid,patch){if(!pid)return;events.set(pid,{...events.get(pid),...patch});if(events.size>24)events.delete(events.keys().next().value);draw();}
  const listeners={
    executing:e=>{const d=e.detail||{};record(d.prompt_id,{node:d.node,value:null,max:null});},
    progress:e=>{const d=e.detail||{};record(d.prompt_id,{node:d.node,value:d.value,max:d.max});},
    progress_state:e=>{const d=e.detail||{};const active=Object.values(d.nodes||{}).find(n=>n.state==='running');if(active)record(d.prompt_id,{node:active.node_id,value:active.value,max:active.max});},
    execution_error:e=>{const d=e.detail||{};record(d.prompt_id,{error:d.exception_message||'执行失败，请查看任务错误。'});},
  };
  for(const [name,fn] of Object.entries(listeners))api.addEventListener(name,fn);
  function draw(){
    const live=events.get(job?.prompt_id)||{}, running=job?.status==='running';
    const error=connectionError||job?.error||live.error;
    root.classList.toggle('error',!!error);
    title.textContent=error?'任务需要处理':submitting?'正在提交任务…':running?`进行中 · ${job.phase||'处理中'}`:job?.status==='done'?'本次任务已完成':job?.status==='stopped'?'任务已暂停':job?.status==='interrupted'?'任务已中断，可继续未完成内容':'任务进度 · 尚未开始';
    const node=app.graph?.getNodeById?.(live.node);
    const nodeName=node?.title||node?.comfyClass||(live.node?'节点 '+live.node:'');
    const measurable=running&&Number(live.max)>1&&Number.isFinite(Number(live.value));
    if(measurable&&!error){meter.value=Math.min(100,100*Number(live.value)/Number(live.max));detail.textContent=`${nodeName} · ${live.value} / ${live.max} 步（${Math.floor(meter.value)}%）`;}
    else {if(running||submitting)meter.removeAttribute('value');else meter.value=job?.status==='done'?100:0;
      detail.textContent=error||(running?`${queueLabel||'已提交，正在确认执行状态'}${nodeName?' · '+nodeName:''} · 当前阶段未提供百分比，完成后自动进入下一步。`:submitting?'正在检查参数并提交到 ComfyUI，请勿重复点击。':'生成、重绘、AI润色的进度均显示在这里。');}
    const seconds=job?.started&&running?Math.max(0,Math.floor(Date.now()/1000-job.started)):0;
    totals.textContent=[job?.total?`本次已完成 ${(job.completed||[]).length} / ${job.total} 项`:'',running?`已用时 ${Math.floor(seconds/60)}分${seconds%60}秒`:'',job?.prompt_id?'任务 '+job.prompt_id.slice(0,8):''].filter(Boolean).join(' · ');
  }
  const clock=setInterval(draw,1000);
  return {root,
    submitting(){submitting=true;connectionError='';draw();},
    error(message){submitting=false;connectionError=message;draw();},
    async update(next){
      const ticket=++epoch;job=next;submitting=false;connectionError='';draw();
      if(job?.status!=='running'){queueLabel='';return;}
      try{const r=await api.fetchApi('/queue');if(!r.ok)throw Error('无法读取 ComfyUI 队列');const q=await r.json();if(ticket!==epoch)return;
        const index=(q.queue_pending||[]).findIndex(row=>row[1]===job.prompt_id);
        queueLabel=(q.queue_running||[]).some(row=>row[1]===job.prompt_id)?'ComfyUI 正在执行':index>=0?`正在排队，前面 ${index} 个任务`:'正在切换执行阶段';draw();
      }catch(e){if(ticket===epoch){connectionError='连接暂时中断，正在重连；不会重复提交任务。';draw();}}
    },
    dispose(){clearInterval(clock);epoch++;for(const [name,fn]of Object.entries(listeners))api.removeEventListener(name,fn);}
  };
}
