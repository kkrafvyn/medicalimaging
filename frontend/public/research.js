export function mountResearch({state,icon,escapeHtml,feedback}) {
  const $=s=>document.querySelector(s);
  const button=$('#inspect-button');
  const panel=document.createElement('div');panel.className='research-mode';
  panel.innerHTML='<label><input type="checkbox" id="research-mode" disabled><span><strong>Experimental model analysis</strong><small>Recognize supported image types and show candidate masks. Research predictions are not diagnoses.</small></span></label>';
  button.before(panel);
  const mode=$('#research-mode');
  const overlay=document.createElement('canvas');overlay.id='analysis-overlay';overlay.className='analysis-overlay';overlay.width=640;overlay.height=640;overlay.hidden=true;
  overlay.setAttribute('aria-label','Experimental candidate mask overlay');$('#dropzone').append(overlay);
  const toggle=document.createElement('button');toggle.id='toggle-overlay';toggle.className='text-button';toggle.hidden=true;
  toggle.innerHTML=icon('focus')+'Candidate overlay';toggle.setAttribute('aria-pressed','true');
  $('.viewer-toolbar').append(toggle);
  let overlayReady=false;

  function alignOverlay() {
    const image=$('#image-preview');
    overlay.style.width=`${image.clientWidth}px`;overlay.style.height=`${image.clientHeight}px`;
    overlay.style.transform=`translate(-50%, -50%) scale(${state.zoom})`;
  }
  function clearOverlay(){overlayReady=false;overlay.hidden=true;toggle.hidden=true;overlay.getContext('2d').clearRect(0,0,640,640);}
  function refresh() {
    const capability=state.status?.capabilities||{};
    const scopes=capability.experimental_localization_scopes||[];
    const typeLabels={AbdomenCT:'abdomen CT',BreastMRI:'breast MRI',CXR:'chest X-ray',ChestCT:'chest CT',Hand:'hand X-ray',HeadCT:'head CT',ColorectalEndoscopy:'colorectal endoscopy',BrainFLAIR:'brain FLAIR MRI'};
    const supported=(capability.supported_image_types||[]).map(t=>typeLabels[t]||t).join(', ');
    const targets=scopes.map(s=>`${s.target} (${typeLabels[s.image_type]||s.image_type})`).join('; ');
    mode.disabled=!capability.experimental_anatomy;
    if(mode.disabled)mode.checked=false;
    if(!state.busy)$('#inspect-label').textContent=mode.checked?'Analyze research image':'Inspect image';
    const rows=document.querySelectorAll('.readiness-list>div');
    if(rows[1]) {
      rows[1].lastElementChild.textContent=capability.experimental_anatomy?'Experimental':'Not ready';
      rows[1].lastElementChild.className=capability.experimental_anatomy?'ready-text':'muted-text';
    }
    if(rows[2]) {
      rows[2].lastElementChild.textContent=capability.experimental_localization?(scopes.length>1?'See coverage':'Limited coverage'):'Not ready';
      rows[2].lastElementChild.className=capability.experimental_localization?'ready-text':'muted-text';
    }
    if(capability.experimental_anatomy) {
      $('.coverage-note p').textContent=`Recognized image types: ${supported}. Candidate highlighting: ${targets||capability.localization_scope||'not available'}. Other images may be misclassified. Detection is limited to these targets and compatible image preparation.`;
      $('#models-view .notice').textContent='Experimental model outputs are available with explicit opt-in. These are limited research predictions without independent clinical review; model cards state coverage and evaluation limits.';
      $('.guide-grid article:last-child p').textContent=`Experimental mode suggests a supported image type. Candidate highlighting covers: ${targets||capability.localization_scope||'not available'}. Brain MRI requires axial FLAIR; CT requires compatible windowing. It does not diagnose disease or detect all abnormalities. Confirm the input type; unsupported images may be misclassified.`;
    }
  }
  mode.addEventListener('change',()=>{clearOverlay();refresh();});
  new MutationObserver(()=>{clearOverlay();refresh();}).observe($('#image-count'),{childList:true});
  new MutationObserver(refresh).observe($('#connection-label'),{childList:true});
  $('#image-preview').addEventListener('load',alignOverlay);window.addEventListener('resize',alignOverlay);
  ['zoom-in','zoom-out','reset-view'].forEach(id=>$(`#${id}`).addEventListener('click',alignOverlay));
  toggle.addEventListener('click',()=>{if(overlayReady){overlay.hidden=!overlay.hidden;toggle.setAttribute('aria-pressed',String(!overlay.hidden));}});

  button.addEventListener('click',async event=>{
    if(!mode.checked)return;
    event.preventDefault();event.stopImmediatePropagation();
    if(!state.file||state.synthetic||state.busy)return;
    state.busy=true;const request=++state.request;button.disabled=true;clearOverlay();
    $('#inspect-label').textContent='Running research models…';
    feedback('Running experimental recognition and any eligible candidate model. Coverage depends on the image type, modality, and published evaluation.');
    try {
      const response=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':state.file.type,'X-Research-Mode':'experimental'},body:state.file,signal:AbortSignal.timeout(60000)});
      const result=await response.json();if(request!==state.request)return;
      if(!response.ok)throw new Error(result.error||'Research analysis failed.');
      state.result={...result,context:{region:$('#body-region').value,notes:$('#study-notes').value},file_name:state.file.name};
      const anatomy=result.anatomy||{},localization=result.localization||{};
      const predicted=anatomy.status==='predicted';
      const candidates=localization.status==='candidate'?(localization.boxes||[]).length:0;
      const label=predicted?anatomy.label:'Could not identify';
      const score=predicted&&typeof anatomy.model_score==='number'?`${(anatomy.model_score*100).toFixed(1)}%`:'Not accepted';
      $('#inspection-results').innerHTML=`<div class="experimental-banner">${icon('flask')}Experimental research output · Confirm the predicted image type.</div><div class="result-grid"><div><span>Predicted image type</span><strong>${escapeHtml(label)}</strong></div><div><span>Model score · not calibrated</span><strong>${score}</strong></div><div><span>Candidate areas</span><strong>${localization.status==='candidate'?candidates:'Not available'}</strong></div></div><p class="result-message">${escapeHtml(localization.status==='candidate'?`Amber marks show ${localization.label||'experimental candidates'}. They are not confirmed faulty tissue.`:(anatomy.reason||localization.reason||'No localization model is available for this image.'))}</p><ul class="model-limitations">${(result.limitations||[]).map(line=>`<li>${escapeHtml(line)}</li>`).join('')}</ul>`;
      $('#results-section').hidden=false;
      if(localization.status==='candidate'&&localization.mask_png_base64) {
        const mask=new Image();
        mask.onload=()=>{
          if(request!==state.request)return;
          const context=overlay.getContext('2d');context.clearRect(0,0,640,640);context.imageSmoothingEnabled=false;
          context.drawImage(mask,0,0,640,640);context.strokeStyle='#ffc062';context.lineWidth=2;context.setLineDash([8,5]);
          for(const box of localization.boxes||[])context.strokeRect(box.x*640,box.y*640,box.width*640,box.height*640);
          overlayReady=true;overlay.hidden=false;toggle.hidden=false;toggle.setAttribute('aria-pressed','true');alignOverlay();
        };
        mask.src=`data:image/png;base64,${localization.mask_png_base64}`;
      }
      feedback(predicted?`Experimental prediction: ${label}. ${localization.status==='candidate'?'Candidate overlay is available; it is not a confirmed abnormality.':'No faulty-area prediction is available for this image type.'}`:'The model abstained. Try a supported image type; no findings have been generated.');
    } catch(error) {if(request===state.request)feedback(error.name==='TimeoutError'?'The backend is taking longer than expected. Please retry.':error.message,true);}
    finally {if(request===state.request){state.busy=false;button.disabled=!state.file||state.synthetic;refresh();}}
  },{capture:true});
  refresh();
}
