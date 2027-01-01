export function mountJobs({escapeHtml}) {
  const $=s=>document.querySelector(s);
  let active=false,access='',items=[],models=[],cursor=null,timer=null,loading=false,submitting=false,ready=false,connectionChecked=false,controller=null,submitController=null,generation=0,history=false;
  function message(text,error=false){const el=$('#jobs-feedback');el.textContent=text;el.hidden=!text;el.className=`feedback${error?' error':''}`;}
  function canSubmit(){return ready&&!loading&&!submitting&&!!$('#job-model').value&&!!$('#job-device').value&&/^[a-f0-9]{64}$/.test($('#job-input').value)&&$('#job-consent').checked;}
  function controls(){
    $('#refresh-jobs').disabled=loading||submitting;$('#load-more-jobs').disabled=loading||submitting;
    $('#submit-job').disabled=!canSubmit();$('#submit-job').textContent=submitting?'Submitting…':'Submit research job';
    $('#job-model').disabled=!ready||submitting;$('#job-device').disabled=!ready||submitting||!$('#job-model').value;
    $('#job-input').disabled=!ready||submitting;$('#job-consent').disabled=!ready||submitting;
  }
  function render(){
    const focusedResult=document.activeElement?.dataset?.copyResult;
    const filtered=items.filter(j=>$('#job-filter').value==='all'||j.state===$('#job-filter').value);
    const labels={queued:'Queued',running:'Running',done:'Completed',failed:'Failed'};
    $('#jobs-summary').hidden=!ready;
    $('#jobs-layout').hidden=!ready;
    $('#jobs-summary').innerHTML=Object.entries(labels).map(([state,label])=>`<div class="job-stat"><strong>${items.filter(j=>j.state===state).length}</strong><span>${label} · loaded jobs</span></div>`).join('');
    $('#jobs-content').innerHTML=!ready?'<div class="empty-models"><h2>Queue not available</h2><p>Connect and unlock the research queue to view live job states.</p></div>':!filtered.length?`<div class="empty-models"><h2>${items.length?'No jobs match this filter':'No submitted jobs'}</h2><p>${items.length?'Choose another state to see loaded jobs.':'Submit a prepared input to a qualified model, or refresh to check again.'}</p></div>`:filtered.map(j=>`<article class="job-row"><div class="job-row-heading"><h3>${escapeHtml(j.model.split('@')[0])}</h3><span class="job-state ${escapeHtml(j.state)}">${labels[j.state]}</span></div><code>${escapeHtml(j.id)}</code><dl><dt>Device</dt><dd>${j.device==='cuda'?'GPU · CUDA':'CPU'}</dd><dt>Attempts</dt><dd>${j.attempts} / ${j.max_attempts}</dd><dt>Submitted</dt><dd>${escapeHtml(new Date(j.created_at).toLocaleString())}</dd><dt>Model version</dt><dd><code>${escapeHtml(j.model)}</code></dd><dt>Input digest</dt><dd><code>${escapeHtml(j.input_key)}</code></dd></dl>${j.state==='queued'&&j.attempts?'<p class="field-hint">Waiting for an automatic retry. A worker will claim the job when its backoff expires.</p>':''}${j.state==='failed'?'<p class="field-hint">Retry limit reached. Operator investigation is required.</p>':''}${j.state==='done'&&j.result_key?`<div class="job-result"><p>Immutable result object · retrieve through authorized research storage</p><code>${escapeHtml(j.result_key)}</code><button type="button" class="text-button" data-copy-result="${escapeHtml(j.id)}">Copy result key</button></div>`:''}</article>`).join('');
    $('#load-more-jobs').hidden=!ready||!cursor;controls();
    if(focusedResult)document.querySelector(`[data-copy-result="${CSS.escape(focusedResult)}"]`)?.focus({preventScroll:true});
  }
  function devices(){const previous=$('#job-device').value,model=models.find(m=>m.id===$('#job-model').value);$('#job-device').replaceChildren(...(model?.devices||[]).map(d=>new Option(d==='cuda'?'GPU · CUDA':'CPU',d)));if(model?.devices.includes(previous))$('#job-device').value=previous;controls();}
  function renderModels(){const selected=$('#job-model').value;$('#job-model').replaceChildren(new Option(models.length?'Choose a qualified model':'No qualified models available',''),...models.map(m=>new Option(m.id,m.id)));if(models.some(m=>m.id===selected))$('#job-model').value=selected;devices();}
  async function request(query='',options={},signal){
    const res=await fetch('/api/jobs'+query,{cache:'no-store',signal:signal||AbortSignal.timeout(15000),...options,headers:{...(access?{'X-Dashboard-Access':access}:{}),...(options.headers||{})}});
    const data=await res.json();
    if(!res.ok){const error=new Error(data.error||'Queue request failed.');error.status=res.status;error.configured=data.configured;throw error;}
    return data;
  }
  async function refresh(append=false){
    if(loading||submitting||!active)return;
    loading=true;const current=++generation;controller=new AbortController();const signal=AbortSignal.any([controller.signal,AbortSignal.timeout(15000)]);controls();
    try{
      if(!connectionChecked){await request('?connection=1',{},signal);connectionChecked=true;}
      if(!access){$('#jobs-access-form').hidden=false;$('#jobs-updated').textContent='Cloud service configured. Operator access is required.';return;}
      const [page,catalog]=await Promise.all([request(append&&cursor?'?before='+encodeURIComponent(cursor):'',{},signal),request('?models=1',{},signal)]);
      if(current!==generation||!active)return;
      const previous=new Map((append?items:[]).map(j=>[j.id,j]));for(const job of page.jobs)previous.set(job.id,job);
      items=[...previous.values()];models=catalog.models;cursor=page.next_cursor;ready=true;history=append;schedule();
      $('#jobs-access-form').hidden=true;$('#lock-jobs').hidden=false;$('#jobs-updated').textContent=`Updated ${new Date().toLocaleTimeString()} · ${append?'older jobs shown; automatic refresh paused. Refresh returns to recent jobs':'refreshes every 10 seconds while this tab is visible'}.`;
      renderModels();render();message('');
    }catch(error){
      if(current!==generation||!active)return;
      ready=false;items=[];models=[];cursor=null;renderModels();render();
      if(error.status===401){access='';$('#jobs-access-form').hidden=false;$('#lock-jobs').hidden=true;}
      $('#jobs-updated').textContent=error.configured===false?'Cloud jobs are not connected. No queue data is being displayed.':'Queue connection unavailable. Refresh to request current information.';
      message(error.name==='TimeoutError'?'The cloud queue did not respond in time.':error.message,true);
    }finally{if(current===generation){loading=false;controller=null;controls();}}
  }
  function lock(){generation++;controller?.abort();submitController?.abort();submitController=null;loading=false;submitting=false;access='';ready=false;items=[];models=[];cursor=null;$('#jobs-access').value='';$('#job-input').value='';$('#job-consent').checked=false;$('#jobs-access-form').hidden=!connectionChecked;$('#lock-jobs').hidden=true;$('#jobs-updated').textContent='Queue locked. No job data is displayed. Processing already submitted may continue on the server.';renderModels();render();message('');}
  $('#jobs-access-form').addEventListener('submit',e=>{e.preventDefault();access=$('#jobs-access').value;$('#jobs-access').value='';refresh();});
  $('#lock-jobs').addEventListener('click',lock);
  $('#refresh-jobs').addEventListener('click',()=>{connectionChecked=false;refresh();});
  $('#load-more-jobs').addEventListener('click',()=>refresh(true));
  $('#job-filter').addEventListener('change',render);$('#job-model').addEventListener('change',devices);
  ['job-device','job-input','job-consent'].forEach(id=>{$('#'+id).addEventListener('input',controls);$('#'+id).addEventListener('change',controls);});
  $('#jobs-content').addEventListener('click',async e=>{const button=e.target.closest('[data-copy-result]');if(!button)return;const job=items.find(j=>j.id===button.dataset.copyResult);if(!job?.result_key)return;try{await navigator.clipboard.writeText(job.result_key);message('Result object key copied.');}catch{message('Clipboard unavailable. Select and copy the displayed object key.',true);}});
  $('#job-form').addEventListener('submit',async e=>{
    e.preventDefault();if(!canSubmit())return;submitting=true;const ticket=generation,postController=new AbortController();submitController=postController;controls();
    try{
      const data=await request('',{method:'POST',headers:{'Content-Type':'application/json','X-Research-Mode':'experimental'},body:JSON.stringify({model:$('#job-model').value,device:$('#job-device').value,input_key:$('#job-input').value})},AbortSignal.any([postController.signal,AbortSignal.timeout(15000)]));
      if(ticket!==generation||!active)return;
      $('#job-input').value='';$('#job-consent').checked=false;$('#job-filter').value='all';
      submitting=false;await refresh();if(active&&access)message(`Job ${data.id} accepted. ${ready?'Duplicate inputs for the same model and device reuse their existing job.':'Current status is unavailable; refresh before submitting again.'}`);
    }catch(error){if(ticket===generation&&active)message(error.message+' Refresh the queue before submitting again.',true);}
    finally{if(submitController===postController){submitController=null;submitting=false;controls();}}
  });
  function schedule(){clearInterval(timer);timer=null;if(active&&!document.hidden&&!history)timer=setInterval(()=>{if(access)refresh();},10000);}
  document.addEventListener('visibilitychange',()=>{schedule();if(active&&!document.hidden&&access&&!history)refresh();});
  renderModels();render();
  return {setActive(value){active=value;schedule();if(active)refresh();else{generation++;controller?.abort();submitController?.abort();controller=null;submitController=null;loading=false;submitting=false;controls();}}};
}
