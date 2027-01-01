import { mountViewer } from './viewer.js';
import { mountResearch } from './research.js';
import { mountCatalog } from './catalog.js';
import { mountJobs } from './jobs.js';

export function mountWorkspace({icon,escapeHtml}) {
  const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
  const state={file:null,url:null,loaded:false,result:null,status:null,busy:false,request:0,statusChecking:false,controller:null,checkedAt:null};
  const viewer=mountViewer(),catalog=mountCatalog({state,escapeHtml});
  function feedback(message,error=false){const el=$('#feedback');el.textContent=message;el.className=`feedback${error?' error':''}`;el.hidden=!message;}
  document.addEventListener('viewer-message',e=>feedback(e.detail,true));
  function updateControls(){
    const has=!!state.file,available=!!state.status?.capabilities?.experimental_anatomy,mode=$('#research-mode');
    mode.disabled=!available||state.busy;
    $('#inspect-button').disabled=!state.loaded||!available||!mode.checked||state.busy;
    $('#choose-image').disabled=state.busy;$('#study-notes').disabled=state.busy;
    ['zoom-in','zoom-out','reset-view','fullscreen-view'].forEach(id=>$(`#${id}`).disabled=!state.loaded);
    $('#cancel-analysis').hidden=!state.busy;$('#inspect-label').textContent=state.busy?'Analyzing…':'Analyze image';
    $('#analysis-state').textContent=state.busy?'Analyzing':state.result?'Ready to review':!has?'Awaiting image':!state.loaded?'Checking file':!available?'Service unavailable':!mode.checked?'Consent required':'Ready';
    $('#analysis-state').className=`model-badge${state.result||state.busy?' available':''}`;
    $('#input-check p').textContent=!has?'Choose an image to check its format and size.':!state.loaded?'Decoding your image…':'File format and size checked. Confirm the model coverage and preparation below.';
    $('#action-hint').textContent=state.busy?'Waiting for the service. This can take up to a minute.':!has?'Choose an image to continue.':!state.loaded?'Checking that the image opens correctly.':state.result?'Results are ready to review. Analyze again only if you want a new request.':state.statusChecking?'Checking the analysis service…':!state.status?'Service disconnected. Use Reconnect above to try again.':!available?'Connected, but no image-recognition model is enabled.':!mode.checked?'Read the scope and accept the research notice.':'Ready. Your image has not been submitted.';
    $('#dropzone').setAttribute('aria-busy',String(state.busy));
    const current=state.result?'review':state.busy?'analyze':has?'check':'upload',steps=['upload','check','analyze','review'];
    $$('[data-step]').forEach(el=>{const active=el.dataset.step===current;el.classList.toggle('current',active);el.classList.toggle('complete',steps.indexOf(el.dataset.step)<steps.indexOf(current));if(active)el.setAttribute('aria-current','step');else el.removeAttribute('aria-current');});
  }
  function renderFile(){
    const has=!!state.file;
    $('#empty-view').hidden=has;$('#image-layer').hidden=!has;$('#file-meta').hidden=!has;$('#viewer-badge').hidden=!has;
    if(has)$('#image-preview').src=state.url;else $('#image-preview').removeAttribute('src');
    $('#file-name').textContent=has?state.file.name:'';
    $('#file-details').textContent=has?`${(state.file.size/1024).toFixed(1)} KB · ${state.file.type.replace('image/','').toUpperCase()}`:'';
    $('#choose-label').textContent=has?'Replace image':'Choose image';
    $('#dropzone').setAttribute('role',has?'group':'button');$('#dropzone').tabIndex=0;
    $('#dropzone').setAttribute('aria-label',has?'Image viewer. Use plus and minus to zoom, arrow keys to pan, zero to fit.':'Upload a PNG or JPEG image');
    updateControls();
  }
  function invalidate(){state.controller?.abort();state.controller=null;state.request++;state.busy=false;state.result=null;$('#results-section').hidden=true;viewer.clearOverlay();}
  function clearFile(){invalidate();if(state.url)URL.revokeObjectURL(state.url);state.file=null;state.url=null;state.loaded=false;$('#file-input').value='';$('#study-notes').value='';$('#research-mode').checked=false;viewer.reset();feedback('');renderFile();}
  function selectFile(file){
    if(!file)return;
    if(!['image/png','image/jpeg'].includes(file.type))return feedback('Choose a PNG or JPEG. DICOM and volume inputs are not supported in this viewer.',true);
    if(file.size>4*1024*1024)return feedback('Choose an image no larger than 4 MB.',true);
    if(!file.size)return feedback('This file is empty. Choose another image.',true);
    invalidate();if(state.url)URL.revokeObjectURL(state.url);viewer.reset();
    state.file=file;state.url=URL.createObjectURL(file);state.loaded=false;$('#study-notes').value='';feedback('');renderFile();
  }
  $('#file-input').addEventListener('change',e=>{selectFile(e.target.files[0]);e.target.value='';});
  $('#choose-image').addEventListener('click',()=>$('#file-input').click());
  $('#dropzone').addEventListener('click',()=>{if(!state.file&&!state.busy)$('#file-input').click();});
  $('#dropzone').addEventListener('keydown',e=>{if(!state.file&&(e.key==='Enter'||e.key===' ')){e.preventDefault();$('#file-input').click();}});
  ['dragover','dragenter'].forEach(type=>$('#dropzone').addEventListener(type,e=>{e.preventDefault();$('#dropzone').classList.add('dragging');}));
  ['dragleave','drop'].forEach(type=>$('#dropzone').addEventListener(type,e=>{e.preventDefault();$('#dropzone').classList.remove('dragging');}));
  $('#dropzone').addEventListener('drop',e=>{if(state.busy)return;if(e.dataTransfer.files.length!==1)return feedback('Choose one image at a time.',true);selectFile(e.dataTransfer.files[0]);});
  $('#remove-file').addEventListener('click',clearFile);
  $('#image-preview').addEventListener('load',()=>{if(state.file){state.loaded=true;$('#file-details').textContent=`${(state.file.size/1024).toFixed(1)} KB · ${state.file.type.replace('image/','').toUpperCase()} · ${$('#image-preview').naturalWidth} × ${$('#image-preview').naturalHeight}`;updateControls();}});
  $('#image-preview').addEventListener('error',()=>{if(state.file){clearFile();feedback('This image could not be opened. Choose a valid PNG or JPEG.',true);}});
  $('#export-result').addEventListener('click',()=>{
    if(!state.result)return;
    const report={...state.result,context:{region:'auto',notes:$('#study-notes').value},schema_version:2,generated_at:new Date().toISOString(),research_only:true,clinical_use:false};
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;a.download='medical-image-analysis.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  async function checkStatus(){
    if(state.statusChecking)return;state.statusChecking=true;state.status=null;
    $('#connection-label').textContent='Connecting…';$('.status-dot').className='status-dot pending';$('#connection-button').disabled=true;catalog.render();updateControls();
    try{const response=await fetch('/api/status',{cache:'no-store',signal:AbortSignal.timeout(60000)});if(!response.ok)throw new Error('unavailable');state.status=await response.json();state.checkedAt=Date.now();$('#connection-label').textContent='Connected';$('.status-dot').className='status-dot';}
    catch{state.status=null;$('#connection-label').textContent='Reconnect';$('.status-dot').className='status-dot offline';}
    finally{state.statusChecking=false;$('#connection-button').disabled=false;catalog.render();research.refresh();updateControls();}
  }
  $('#connection-button').addEventListener('click',checkStatus);$$('.refresh-models').forEach(b=>b.addEventListener('click',checkStatus));
  const research=mountResearch({state,escapeHtml,feedback,updateControls,viewer});
  const jobs=mountJobs({escapeHtml});
  function route(focus=false){
    const name=location.hash.slice(1),view=['workspace','models','training','jobs'].includes(name)?name:'workspace';
    $$('.view').forEach(el=>el.hidden=el.id!==`${view}-view`);
    $$('.nav-item').forEach(el=>{const active=el.dataset.view===view;el.classList.toggle('active',active);if(active)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');});
    document.title=`${{workspace:'Analyze',models:'Models',training:'Training history',jobs:'Research jobs'}[view]} — Medical Imaging`;
    jobs.setActive(view==='jobs');window.scrollTo({top:0,behavior:'instant'});
    if(focus){const heading=$(`#${view}-view h1`);heading.tabIndex=-1;heading.focus({preventScroll:true});}
  }
  window.addEventListener('hashchange',()=>route(true));$('.skip-link').addEventListener('click',e=>{e.preventDefault();$('#main-content').focus();});
  renderFile();catalog.render();route();checkStatus();
}
