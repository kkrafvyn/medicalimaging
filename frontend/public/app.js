import { mountResearch } from './research.js';
const icons = {
  layers:'<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>',
  chevrons:'<path d="m8 8 4-4 4 4m-8 8 4 4 4-4"/>',
  scan:'<path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M7 12h10M12 7v10"/>',
  box:'<path d="m12 3 9 5v9l-9 5-9-5V8l9-5Z"/><path d="m3 8 9 5 9-5M12 13v9m-5-17 10 5"/>',
  activity:'<path d="M2 12h5l3-8 4 16 3-8h5"/>',
  book:'<path d="M12 5c-4-3-8-2-10-1v15c4-2 7-2 10 0 3-2 6-2 10 0V4c-2-1-6-2-10 1Zm0 0v14"/>',
  flask:'<path d="M9 3h6m-5 0v6l-6 10a1 1 0 0 0 1 2h14a1 1 0 0 0 1-2L14 9V3M8 14h8"/>',
  github:'<path d="M9 19c-5 1-5-3-7-3m14 6v-4c0-1-.3-1.7-1-2 3-.3 6-1.5 6-6a5 5 0 0 0-1.3-3.5A4.7 4.7 0 0 0 19.6 3S18.5 2.7 16 4a13 13 0 0 0-7 0C6.5 2.7 5.4 3 5.4 3a4.7 4.7 0 0 0-.1 3.5A5 5 0 0 0 4 10c0 4.5 3 5.7 6 6-.6.4-1 1-1 2v4"/>',
  layout:'<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M9 3v18"/>',
  plus:'<path d="M12 5v14M5 12h14"/>', minus:'<path d="M5 12h14"/>',
  shield:'<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6l8-3Z"/><path d="m8 12 3 3 5-6"/>',
  upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 15v5a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5"/>',
  rotate:'<path d="M3 10a9 9 0 1 1 1 8M3 4v6h6"/>',
  sparkle:'<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3Zm7-2v4m-2-2h4"/>',
  file:'<path d="M14 2H5a1 1 0 0 0-1 1v18a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1V8l-6-6Zm0 0v6h6M8 13h8m-8 4h5"/>',
  close:'<path d="m6 6 12 12M6 18 18 6"/>',
  sliders:'<path d="M4 7h8m4 0h4M4 17h3m4 0h9"/><circle cx="14" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  body:'<circle cx="12" cy="4" r="2"/><path d="m5 10 5-2h4l5 2m-9-2v7l-2 7m6-14v7l2 7M9 14h6"/>',
  lock:'<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V6a4 4 0 0 1 8 0v4m-4 5v2"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  focus:'<circle cx="12" cy="12" r="6"/><path d="M12 2v4m0 12v4M2 12h4m12 0h4"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10h.01"/>',
  download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  brain:'<path d="M12 18V5c-2-4-6-2-6 1-4 0-4 5-2 6-2 4 1 7 4 6 0 4 4 4 4 0Zm0-13c2-4 6-2 6 1 4 0 4 5 2 6 2 4-1 7-4 6 0 4-4 4-4 0M6 6l2 2m10-2-2 2M5 12l3-1m11 1-3-1"/>',
  lungs:'<path d="M12 3v8m0-3L9 11m3-3 3 3M9 8c-2-2-4 1-6 7-2 6 3 7 6 4V8Zm6 0c2-2 4 1 6 7 2 6-3 7-6 4V8Z"/>',
  bone:'<path d="m8 5 11 11c5-1 5 4 2 5-1 3-6 3-5-2L5 8C0 9 0 4 3 3c1-3 6-3 5 2Z"/>',
  refresh:'<path d="M20 8a8 8 0 0 0-14-3L3 8m0-5v5h5m-4 8a8 8 0 0 0 14 3l3-3m0 5v-5h-5"/>'
};
const icon = (name, cls='') => `<svg class="icon ${cls}" viewBox="0 0 24 24" aria-hidden="true">${icons[name] || icons.scan}</svg>`;
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const escapeHtml = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function hydrateIcons(root=document) { root.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML=icon(el.dataset.icon); }); }
hydrateIcons();
const state = { file:null, url:null, synthetic:false, zoom:1, result:null, status:null, busy:false, request:0, statusChecking:false };
const anatomy = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 370" fill="none"><g stroke="#9db3a4" stroke-width=".8"><ellipse cx="90" cy="32" rx="20" ry="25"/><path d="M79 56v11L51 78 37 104 23 172l7 8 14-32 13-39 4 55-4 46 8 65 3 76h12l10-114 10 114h12l3-76 8-65-4-46 4-55 13 39 14 32 7-8-14-68-14-26-28-11V56"/><path d="M79 68h22m-41 29 30 12 30-12M90 80v151M68 121q22 11 44 0m-44 10q22 11 44 0m-44 10q22 11 44 0m-42 14q20 11 40 0m-35 22h30m-36 23 21 12 21-12M74 219l16 12 16-12m-41 56h17m16 0h17M69 310h10m22 0h10"/><path d="M83 89c-19-8-24 19-17 40 9 5 18-2 17-16V89Zm14 0c19-8 24 19 17 40-9 5-18-2-17-16V89Z" fill="#86a28c18"/><ellipse cx="90" cy="32" rx="13" ry="17" fill="#b7cdb022"/><path d="M66 164q30-12 46 2l-7 22H77Z" fill="#a7c49a15"/></g><g stroke="#c8e2ba" stroke-width=".4" opacity=".5"><path d="M10 32h160M10 109h160M10 177h160M10 275h160M90 0v365"/></g></svg>`;
$('#anatomy-illustration').innerHTML=anatomy;

function route() {
  const allowed=['workspace','models','training','guide'];
  const name=location.hash.slice(1); const view=allowed.includes(name)?name:'workspace';
  $$('.view').forEach(el=>el.hidden=el.id!==`${view}-view`);
  $$('.nav-item').forEach(el=>{const active=el.dataset.view===view;el.classList.toggle('active',active);if(active)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');});
  $('#breadcrumb-title').textContent={workspace:'Imaging workspace',models:'Model library',training:'Training & releases',guide:'Getting started'}[view];
  document.title=`${$('#breadcrumb-title').textContent} — Medical Imaging`;
  if(view!=='workspace') window.scrollTo({top:0,behavior:'instant'});
}
window.addEventListener('hashchange',route);route();

function feedback(message,error=false) {const el=$('#feedback');el.textContent=message;el.className=`feedback${error?' error':''}`;el.hidden=!message;}
function renderFile() {
  const has=!!state.file;
  $('#empty-view').hidden=has;$('#image-preview').hidden=!has;
  $('#file-meta').hidden=!has;$('#image-count').textContent=has?'1 image':'No image';
  $('#image-preview').src=has?state.url:'';
  $('#preview-label').hidden=!state.synthetic;
  $('#preview-label').textContent='SYNTHETIC ILLUSTRATION · NOT A SCAN';
  $('#file-name').textContent=has?state.file.name:'';
  $('#file-details').textContent=has?`${(state.file.size/1024).toFixed(1)} KB · ${state.synthetic?'Synthetic preview only':state.file.type.replace('image/','').toUpperCase()}`:'';
  $('#viewer-file-label').textContent=has?state.file.name.toUpperCase():'NO IMAGE LOADED';
  $('#viewer-size-label').textContent='— × — PX';
  ['zoom-in','zoom-out','reset-view'].forEach(id=>$(`#${id}`).disabled=!has);
  $('#inspect-button').disabled=!has||state.synthetic||state.busy;
  $('#sample-button').innerHTML=`${icon('sparkle')}Try a synthetic preview<span>↗</span>`;
  state.zoom=1;applyZoom();
}
function selectFile(file) {
  if(!file)return;
  if(!['image/png','image/jpeg'].includes(file.type))return feedback('Please choose a PNG or JPEG. DICOM and 3D volume uploads are not supported yet.',true);
  if(file.size>4*1024*1024)return feedback('This image is larger than 4 MB. Choose a smaller image or export a smaller research copy.',true);
  if(file.size===0)return feedback('That file is empty. Choose a different image.',true);
  state.request++;
  if(state.url)URL.revokeObjectURL(state.url);
  state.file=file;state.url=URL.createObjectURL(file);state.synthetic=false;state.result=null;state.busy=false;
  $('#results-section').hidden=true;$('#inspect-label').textContent='Inspect image';
  feedback('');renderFile();
}
$('#image-preview').addEventListener('load',()=>{
  $('#viewer-size-label').textContent=`${$('#image-preview').naturalWidth} × ${$('#image-preview').naturalHeight} PX`;
});
$('#image-preview').addEventListener('error',()=>{if(state.file){clearFile();feedback('This file could not be displayed as an image. Choose a valid PNG or JPEG.',true);}});
function clearFile() {state.request++;if(state.url)URL.revokeObjectURL(state.url);state.file=null;state.url=null;state.result=null;state.synthetic=false;state.busy=false;$('#results-section').hidden=true;$('#inspect-label').textContent='Inspect image';$('#file-input').value='';feedback('');renderFile();}
$('#file-input').addEventListener('change',e=>selectFile(e.target.files[0]));
$('#dropzone').addEventListener('click',()=>{if(!state.busy)$('#file-input').click();});
$('#dropzone').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('#file-input').click();}});
['dragover','dragenter'].forEach(type=>$('#dropzone').addEventListener(type,e=>{e.preventDefault();$('#dropzone').classList.add('dragging');}));
['dragleave','drop'].forEach(type=>$('#dropzone').addEventListener(type,e=>{e.preventDefault();$('#dropzone').classList.remove('dragging');}));
$('#dropzone').addEventListener('drop',e=>{if(!state.busy)selectFile(e.dataTransfer.files[0]);});
$('#remove-file').addEventListener('click',clearFile);
function applyZoom(){ $('#image-preview').style.transform=`scale(${state.zoom})`;$('#zoom-label').textContent=`${Math.round(state.zoom*100)}%`;}
$('#zoom-in').addEventListener('click',()=>{state.zoom=Math.min(3,state.zoom+.25);applyZoom();});
$('#zoom-out').addEventListener('click',()=>{state.zoom=Math.max(.5,state.zoom-.25);applyZoom();});
$('#reset-view').addEventListener('click',()=>{state.zoom=1;applyZoom();});

$('#sample-button').addEventListener('click',()=>{
  clearFile();
  const ridges=Array.from({length:13},(_,i)=>{
    const y=75+i*23; const left=105-18*Math.sin(i*.7),right=375+18*Math.sin(i*.7);
    return `<path d="M${left} ${y} C ${left+30} ${y-32},205 ${y+29},234 ${y-2} M${right} ${y} C ${right-30} ${y-32},275 ${y+29},246 ${y-2}"/>`;
  }).join('');
  const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="480" height="480" viewBox="0 0 480 480"><defs><radialGradient id="brain"><stop stop-color="#c1c9c5"/><stop offset=".7" stop-color="#a0aaa7"/><stop offset="1" stop-color="#5c6b67"/></radialGradient><filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".17" numOctaves="3" seed="8"/><feColorMatrix type="saturate" values="0"/><feBlend in="SourceGraphic" mode="soft-light"/></filter></defs><rect width="480" height="480" fill="#121d21"/><ellipse cx="240" cy="238" rx="160" ry="204" fill="#273734" stroke="#c0c8c1" stroke-width="9"/><ellipse cx="240" cy="238" rx="147" ry="190" fill="url(#brain)"/><g stroke="#485752" stroke-width="6" fill="none" opacity=".7">${ridges}</g><path d="M240 52v142m0 89v143" stroke="#31443b" stroke-width="4"/><path d="m230 185-28 15 3 45 22 11 4 32 9-14 9 14 4-32 22-11 3-45-28-15-10 18Z" fill="#283b32"/><ellipse cx="240" cy="360" rx="51" ry="36" fill="#83978a" opacity=".5"/><text x="240" y="470" fill="#657e6c" font-family="monospace" font-size="9" text-anchor="middle" letter-spacing="2">SYNTHETIC ANATOMY ILLUSTRATION</text></svg>`;
  state.file=new File([svg],'synthetic-brain-preview.svg',{type:'image/svg+xml'});state.url=URL.createObjectURL(state.file);state.synthetic=true;
  renderFile();feedback('Synthetic illustration loaded for exploring the viewer. This is not a medical scan and cannot be submitted for analysis.');
});

function openNew() {
  if(!state.file&&!$('#study-notes').value){clearFile();$('#body-region').value='auto';$('#file-input').click();return;}
  $('#confirm-dialog').hidden=false;$('#cancel-new').focus();
}
$('#new-study').addEventListener('click',openNew);
function closeDialog(){$('#confirm-dialog').hidden=true;$('#new-study').focus();}
$('#cancel-new').addEventListener('click',closeDialog);
$('#confirm-new').addEventListener('click',()=>{clearFile();$('#study-notes').value='';$('#body-region').value='auto';closeDialog();});
$('#confirm-dialog').addEventListener('click',e=>{if(e.target===$('#confirm-dialog'))closeDialog();});
document.addEventListener('keydown',e=>{
  if($('#confirm-dialog').hidden)return;
  if(e.key==='Escape')closeDialog();
  if(e.key==='Tab'){const first=$('#cancel-new'),last=$('#confirm-new');if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}}
});
$$('[data-region]').forEach(btn=>btn.addEventListener('click',()=>{$('#body-region').value=btn.dataset.region;$('#body-region').focus();$('#body-region').scrollIntoView({block:'center',behavior:'smooth'});}));

$('#inspect-button').addEventListener('click',async()=>{
  if(!state.file||state.synthetic||state.busy)return;
  state.busy=true;const request=++state.request;$('#inspect-button').disabled=true;$('#inspect-label').textContent='Inspecting image…';
  feedback('Checking your image. The free research backend may need a moment to wake up.');
  try {
    const response=await fetch('/api/inspect',{method:'POST',headers:{'Content-Type':state.file.type},body:state.file,signal:AbortSignal.timeout(60000)});
    const result=await response.json();if(request!==state.request)return;
    if(!response.ok)throw new Error(result.error||'Image inspection failed.');
    state.result={...result,context:{region:$('#body-region').value,notes:$('#study-notes').value},file_name:state.file.name};
    $('#inspection-results').innerHTML=`<div class="result-grid"><div><span>Image format</span><strong>${escapeHtml(result.format)}</strong></div><div><span>Image dimensions</span><strong>${Number(result.width)} × ${Number(result.height)}</strong></div><div><span>Image validity</span><strong>Verified</strong></div></div><p class="result-message">Image inspection complete. Anatomy identification and findings are unavailable until compatible models pass review. Your region selection and notes are supplied context, not detected findings.</p>`;
    $('#results-section').hidden=false;feedback('Image inspected successfully. No anatomical or disease findings have been generated.');
  } catch(e) { if(request===state.request)feedback(e.name==='TimeoutError'?'The backend is taking longer than expected to wake up. Please retry.':e.message||'Could not inspect the image.',true); }
  finally {if(request===state.request){state.busy=false;$('#inspect-button').disabled=!state.file||state.synthetic;$('#inspect-label').textContent='Inspect image';}}
});
$('#export-result').addEventListener('click',()=>{
  if(!state.result)return;
  const report={schema_version:1,generated_at:new Date().toISOString(),clinical_use:false,...state.result};
  const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='research-image-inspection.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});

function modelsFromStatus(){return state.status?.models?.models||[];}
function pct(v){return typeof v==='number'?`${(v*100).toFixed(1)}%`:'Not reported';}
function renderModels() {
  const models=modelsFromStatus();$('#model-count').textContent=String(models.length);
  if(!models.length) {
    $('#models-content').innerHTML=`<div class="empty-models">${icon('box')}<h2>A growing library starts with evidence.</h2><p>No published model receipts are available yet. Training results will appear here after a completed run is published to the backend.</p><a href="#training" class="button secondary">Explore the training workflow →</a></div>`;
    $('#training-content').innerHTML=`<div class="empty-models">${icon('activity')}<h2>No published training runs yet</h2><p>Local runs do not appear automatically. Publish a run's model card and receipt to GitHub to update this workspace.</p></div><br>`;
    return;
  }
  $('#models-content').innerHTML=models.map(m=>{
    const metrics=m.evaluation?.metrics||{};
    const enabled=m.experimental_enabled===true;
    const metricName=m.task==='localization'?(typeof metrics.positive_mean_dice==='number'?'Positive-slice test Dice':'Test mean Dice'):'Test balanced accuracy';
    const metricValue=m.task==='localization'?(metrics.positive_mean_dice??metrics.mean_dice):metrics.balanced_accuracy;
    return `<article class="model-card"><span class="model-badge ${enabled?'experimental':''}">${icon('flask')}${enabled?'Experimental · Available':'Trained · Not enabled'}</span><h2>${escapeHtml(m.name||m.model_id)}</h2><p>${escapeHtml(m.description||'Experimental research benchmark.')}</p><div class="model-meta"><div><span>Body region</span><strong>${escapeHtml(m.region||'Not specified')}</strong></div><div><span>Architecture</span><strong>${escapeHtml(m.architecture||'Not specified')}</strong></div><div><span>${metricName}</span><strong>${pct(metricValue)}</strong></div><div><span>Inference status</span><strong>${enabled?'Explicit experimental opt-in':'Disabled · Review required'}</strong></div>${typeof metrics.accepted_accuracy==='number'?`<div><span>Accepted test accuracy</span><strong>${pct(metrics.accepted_accuracy)}</strong></div><div><span>Accepted test coverage</span><strong>${pct(metrics.accepted_coverage)}</strong></div>`:''}${typeof metrics.specificity==='number'?`<div><span>Test specificity</span><strong>${pct(metrics.specificity)}</strong></div>`:''}</div><p>${escapeHtml((m.limitations||[]).join(' '))}</p>${m.release_url?`<a class="text-button" href="${safeLink(m.release_url)}" target="_blank" rel="noopener noreferrer">Checkpoint & model card ↗</a>`:''}</article>`;
  }).join('');
  $('#training-content').innerHTML=`<table class="release-table"><thead><tr><th>MODEL / RUN</th><th>COMPUTE</th><th>HELD-OUT METRIC</th><th>STATUS</th></tr></thead><tbody>${models.map(m=>`<tr><td>${escapeHtml(m.name||m.model_id)}<br><small>${escapeHtml(m.version||'')}</small></td><td>${escapeHtml(m.device||'CPU')}</td><td>${pct(m.task==='localization'?(m.evaluation?.metrics?.positive_mean_dice??m.evaluation?.metrics?.mean_dice):m.evaluation?.metrics?.accuracy)}${m.task==='localization'?' Dice':' accuracy'}</td><td>${m.experimental_enabled?'Experimental · Opt-in':'Trained · Not enabled'}</td></tr>`).join('')}</tbody></table>`;
}
function safeLink(raw){try{const u=new URL(raw);return u.origin==='https://github.com'?escapeHtml(u.href):'#models';}catch{return '#models';}}
async function checkStatus() {
  if(state.statusChecking)return;state.statusChecking=true;
  $('#connection-label').textContent='Connecting';$('.status-dot').className='status-dot pending';
  try {
    const response=await fetch('/api/status',{cache:'no-store',signal:AbortSignal.timeout(60000)});
    if(!response.ok)throw new Error('unavailable');
    state.status=await response.json();$('#connection-label').textContent='Backend connected';$('.status-dot').className='status-dot';renderModels();
  } catch {$('#connection-label').textContent='Retry connection';$('.status-dot').className='status-dot offline';}
  finally{state.statusChecking=false;}
}
$('#connection-button').addEventListener('click',checkStatus);$$('.refresh-models').forEach(b=>b.addEventListener('click',checkStatus));
renderModels();checkStatus();
mountResearch({state,icon,escapeHtml,feedback});
