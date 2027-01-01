export function mountCatalog({state,escapeHtml}) {
const $=s=>document.querySelector(s);
function pct(v){return typeof v==='number'?`${(v*100).toFixed(1)}%`:'Not reported';}
function safeLink(raw){try{const u=new URL(raw);return u.origin==='https://github.com'?escapeHtml(u.href):'#models';}catch{return '#models';}}
function metric(m){const v=m.evaluation?.metrics||{};return m.task==='localization'?{name:typeof v.positive_mean_dice==='number'?'Positive-slice test Dice':'Test Dice',value:v.positive_mean_dice??v.mean_dice}:{name:'Test balanced accuracy',value:v.balanced_accuracy};}
function renderModel(m){
  const score=metric(m),metrics=m.evaluation?.metrics||{};
  return `<article class="model-card"><span class="model-badge ${m.experimental_enabled?'available':''}">${m.experimental_enabled?'Available Â· Experimental':'Not enabled'}</span><h2>${escapeHtml(m.name||m.model_id)}</h2><p>${escapeHtml(m.task==='localization'&&m.region==='colorectal'?'Experimental candidate highlighting for colorectal endoscopy.':m.description||'Research model.')}</p><div class="model-meta"><div><span>Body region</span><strong>${escapeHtml(m.region||'Not specified')}</strong></div><div><span>${score.name}</span><strong>${pct(score.value)}</strong></div></div><details><summary>Evaluation & limitations</summary><p>${escapeHtml((m.limitations||[]).join(' '))}</p><dl><dt>Architecture</dt><dd>${escapeHtml(m.architecture||'Not reported')}</dd><dt>Version</dt><dd>${escapeHtml(m.version||'Not reported')}</dd>${typeof metrics.accepted_coverage==='number'?`<dt>Accepted test coverage</dt><dd>${pct(metrics.accepted_coverage)}</dd>`:''}${typeof metrics.negative_slice_false_positive_rate==='number'?`<dt>Non-lesion slice false positives</dt><dd>${pct(metrics.negative_slice_false_positive_rate)}</dd>`:''}${typeof metrics.specificity==='number'?`<dt>Test specificity</dt><dd>${pct(metrics.specificity)}</dd>`:''}</dl>${m.release_url?`<a class="text-button" href="${safeLink(m.release_url)}" target="_blank" rel="noopener noreferrer">Full model card â†—</a>`:''}</details></article>`;
}
function renderModels(){
  if(!state.status){
    const message=state.statusChecking?'Checking model availabilityâ€¦':'Service unavailable. Reconnect to load current model information.';
    $('#models-content').innerHTML='<div class="empty-models"><h2>'+message+'</h2><p>Availability is not known while disconnected.</p></div>';
    $('#training-content').innerHTML='<div class="empty-models"><h2>'+message+'</h2></div>';
    $('#catalog-updated').textContent='';return;
  }
  $('#catalog-updated').textContent='Last checked '+new Date(state.checkedAt).toLocaleTimeString();

  const models=state.status?.models?.models||[],active=models.filter(m=>m.experimental_enabled),earlier=models.filter(m=>!m.experimental_enabled);
  $('#models-content').innerHTML=(active.length?`<div class="model-grid">${active.map(renderModel).join('')}</div>`:'<div class="empty-models"><h2>No available models</h2><p>The service is connected, but no models are enabled for this workspace.</p></div>')+(earlier.length?`<details class="earlier-models"><summary>Other training runs (${earlier.length})</summary><div class="model-grid">${earlier.map(renderModel).join('')}</div></details>`:'');
  $('#training-content').innerHTML=models.length?`<div class="table-wrap" tabindex="0" role="region" aria-label="Published training runs"><table class="release-table"><thead><tr><th>Model / run</th><th>Test result</th><th>Status</th></tr></thead><tbody>${[...active,...earlier].map(m=>{const score=metric(m);return `<tr><td><strong>${escapeHtml(m.name||m.model_id)}</strong><small>${escapeHtml(m.version||'')}</small></td><td>${pct(score.value)}<small>${score.name}</small></td><td><span class="model-badge ${m.experimental_enabled?'available':''}">${m.experimental_enabled?'Available':'Not enabled'}</span></td></tr>`;}).join('')}</tbody></table></div>`:'<div class="empty-models"><h2>No published runs</h2><p>Completed results appear after they are published from your PC.</p></div>';
}
return {render:renderModels};
}
