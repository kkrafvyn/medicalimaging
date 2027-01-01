export function mountResearch({state,escapeHtml,feedback,updateControls,viewer}) {
  const $=s=>document.querySelector(s),mode=$('#research-mode');
  const labels={AbdomenCT:'abdomen CT',BreastMRI:'breast MRI',CXR:'chest X-ray',ChestCT:'chest CT',Hand:'hand X-ray',HeadCT:'head CT',ColorectalEndoscopy:'colorectal endoscopy',BrainFLAIR:'brain FLAIR MRI'};
  function refresh(){
    const capability=state.status?.capabilities||{},scopes=capability.experimental_localization_scopes||[];
    const supported=(capability.supported_image_types||[]).map(t=>labels[t]||t).join(', ');
    $('#recognition-coverage').textContent=supported?`Image recognition: ${supported}.`:state.status?'No image-recognition model is currently enabled.':'Coverage is unavailable while disconnected. Use Reconnect to try again.';
    $('#highlight-coverage').textContent=scopes.length?`Highlighting: ${scopes.map(s=>`${s.target} (${labels[s.image_type]||s.image_type})`).join('; ')}. Confirm image type, orientation and preparation. Other findings are not assessed.`:'No compatible highlighting coverage is reported. Unsupported images can be misclassified.';
    updateControls();
  }
  mode.addEventListener('change',()=>{if(!mode.checked){state.result=null;$('#results-section').hidden=true;viewer.clearOverlay();feedback('');}updateControls();});
  function stopWaiting(){
    if(!state.busy)return;
    state.controller?.abort();state.controller=null;state.request++;state.busy=false;
    feedback('Stopped waiting and discarded the pending response. Processing may still continue on the server.');updateControls();
  }
  $('#cancel-analysis').addEventListener('click',stopWaiting);
  $('#inspect-button').addEventListener('click',async()=>{
    if(!mode.checked||!state.file||!state.loaded||state.busy||!state.status?.capabilities?.experimental_anatomy)return;
    state.busy=true;state.result=null;const request=++state.request;
    const controller=new AbortController();state.controller=controller;
    const signal=AbortSignal.any([controller.signal,AbortSignal.timeout(60000)]);
    viewer.clearOverlay();$('#results-section').hidden=true;updateControls();feedback('Image submitted. Waiting for the research analysis service…');
    try{
      const response=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':state.file.type,'X-Research-Mode':'experimental'},body:state.file,signal});
      const result=await response.json();if(request!==state.request)return;
      if(!response.ok)throw new Error(result.error||'Analysis failed. Please try again.');
      if(result.clinical_use!==false||result.experimental!==true)throw new Error('The service returned an unsupported research response.');
      state.result={...result,file_name:state.file.name,completed_at:new Date().toISOString()};
      const anatomy=result.anatomy||{},localization=result.localization||{};
      const predicted=anatomy.status==='predicted',candidate=localization.status==='candidate',boxes=Array.isArray(localization.boxes)?localization.boxes:[];
      const score=predicted&&Number.isFinite(anatomy.model_score)?`${(anatomy.model_score*100).toFixed(1)}%`:'Not accepted';
      const message=candidate?'Amber areas are experimental candidates, not confirmed abnormalities.':anatomy.reason||localization.reason||'This image has not been assessed for candidate areas.';
      const highlighting=candidate?(boxes.length?`${boxes.length} outlined region${boxes.length===1?'':'s'}`:'Candidate mask available'):localization.status==='abstained'?'Model abstained':'Not assessed';
      const limitations=Array.isArray(result.limitations)?result.limitations:[];
      $('#inspection-results').innerHTML=`<article class="result-block"><p class="eyebrow">IMAGE IDENTIFICATION</p><h3>${escapeHtml(predicted?anatomy.label||anatomy.image_type:'Not identified')}</h3><span class="model-badge ${predicted?'available':''}">${predicted?'Image type accepted':'Identification abstained'}</span></article><article class="result-block"><p class="eyebrow">CANDIDATE HIGHLIGHTING</p><h3>${escapeHtml(highlighting)}</h3>${localization.label?`<p>${escapeHtml(localization.label)}</p>`:''}<p class="result-message">${escapeHtml(message)}</p></article><p class="unassessed-note"><strong>Not assessed:</strong> disease diagnosis and findings outside the listed model scope. An empty overlay does not establish a normal image.</p><details class="result-details"><summary>Provenance & limitations</summary><dl><dt>Model version</dt><dd>${escapeHtml(result.model_version||'Not reported')}</dd><dt>Highlighting model</dt><dd>${escapeHtml(localization.model_id||localization.model_version||'Not reported')}</dd><dt>Image-type model score</dt><dd>${score} <span class="muted">(uncalibrated)</span></dd><dt>Completed</dt><dd>${escapeHtml(new Date(state.result.completed_at).toLocaleString())}</dd></dl><p class="score-note">A model score is not the probability of disease.</p><ul class="model-limitations">${limitations.map(line=>`<li>${escapeHtml(line)}</li>`).join('')}</ul></details>`;
      $('#results-section').hidden=false;
      if(candidate&&localization.mask_png_base64){
        const mask=new Image();
        mask.onload=()=>{if(request===state.request)viewer.setOverlay(mask,boxes);};
        mask.onerror=()=>{if(request===state.request)feedback('Results are available, but the candidate overlay could not be displayed.',true);};
        mask.src=`data:image/png;base64,${localization.mask_png_base64}`;
      }
      feedback(predicted?'Analysis complete. Review the model scope and candidate limitations.':'Identification abstained. This is not a negative medical finding.');
      $('#results-heading').focus({preventScroll:true});
      if(window.matchMedia('(max-width:760px)').matches)$('#results-section').scrollIntoView({block:'start',behavior:window.matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'});
    }catch(error){
      if(request===state.request)feedback(error.name==='TimeoutError'?'The service did not respond within a minute. Processing may still continue; retry only when appropriate.':error.name==='AbortError'?'Stopped waiting for the service.':error.message,true);
    }finally{if(request===state.request){state.busy=false;state.controller=null;refresh();}}
  });
  return {refresh};
}
