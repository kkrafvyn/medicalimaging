// Image and overlay share one layer to preserve registration during pan/zoom.
export function mountViewer() {
  const $=s=>document.querySelector(s), stage=$('#dropzone'), layer=$('#image-layer'), image=$('#image-preview'), overlay=$('#analysis-overlay');
  let zoom=1,x=0,y=0,baseWidth=0,baseHeight=0,ready=false,hasOverlay=false,showOverlay=true,comparing=false,drag=null;
  const clamp=(v,min,max)=>Math.min(max,Math.max(min,v));
  function render(){
    x=clamp(x,-Math.max(0,(baseWidth*zoom-stage.clientWidth)/2),Math.max(0,(baseWidth*zoom-stage.clientWidth)/2));
    y=clamp(y,-Math.max(0,(baseHeight*zoom-stage.clientHeight)/2),Math.max(0,(baseHeight*zoom-stage.clientHeight)/2));
    layer.style.transform=`translate(-50%, -50%) translate(${x}px, ${y}px) scale(${zoom})`;
    $('#zoom-label').textContent=`${Math.round(zoom*100)}%`;
    overlay.hidden=!hasOverlay||!showOverlay||comparing;
    $('#viewer-badge').textContent=!overlay.hidden?'Candidate overlay':'Original image';
    $('#compare-original').textContent=comparing?'Back to overlay':'Compare original';
    $('#compare-original').setAttribute('aria-pressed',String(comparing));
    $('#toggle-overlay').textContent=showOverlay?'Hide candidates':'Show candidates';
    $('#toggle-overlay').setAttribute('aria-pressed',String(showOverlay));
    stage.classList.toggle('can-pan',ready&&zoom>1);
  }
  function fit(reset=true){
    if(!ready||!image.naturalWidth)return;
    const scale=Math.min(stage.clientWidth*.9/image.naturalWidth,stage.clientHeight*.88/image.naturalHeight);
    baseWidth=image.naturalWidth*scale;baseHeight=image.naturalHeight*scale;
    layer.style.width=`${baseWidth}px`;layer.style.height=`${baseHeight}px`;
    if(reset){zoom=1;x=0;y=0;}render();
  }
  function changeZoom(next,ax=0,ay=0){if(!ready)return;next=clamp(next,.5,8);const ratio=next/zoom;x=ax-(ax-x)*ratio;y=ay-(ay-y)*ratio;zoom=next;render();}
  $('#zoom-in').addEventListener('click',()=>changeZoom(zoom+.25));
  $('#zoom-out').addEventListener('click',()=>changeZoom(zoom-.25));
  $('#reset-view').addEventListener('click',()=>fit());
  image.addEventListener('load',()=>{ready=true;fit();});
  new ResizeObserver(()=>fit(false)).observe(stage);
  stage.addEventListener('wheel',e=>{if(!ready||e.ctrlKey)return;e.preventDefault();const r=stage.getBoundingClientRect();changeZoom(zoom*Math.exp(-e.deltaY*.0015),e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2);},{passive:false});
  stage.addEventListener('pointerdown',e=>{if(!ready||zoom<=1||e.button!==0)return;drag={id:e.pointerId,x:e.clientX,y:e.clientY,px:x,py:y};stage.setPointerCapture(e.pointerId);stage.classList.add('panning');});
  stage.addEventListener('pointermove',e=>{if(drag?.id!==e.pointerId)return;x=drag.px+e.clientX-drag.x;y=drag.py+e.clientY-drag.y;render();});
  const end=e=>{if(drag?.id===e.pointerId){drag=null;stage.classList.remove('panning');}};
  stage.addEventListener('pointerup',end);stage.addEventListener('pointercancel',end);stage.addEventListener('lostpointercapture',end);
  stage.addEventListener('keydown',e=>{
    if(!ready)return;const moves={ArrowLeft:[40,0],ArrowRight:[-40,0],ArrowUp:[0,40],ArrowDown:[0,-40]};
    if(moves[e.key]&&zoom>1){e.preventDefault();x+=moves[e.key][0];y+=moves[e.key][1];render();}
    if(e.key==='+'||e.key==='='){e.preventDefault();changeZoom(zoom+.25);}
    if(e.key==='-'){e.preventDefault();changeZoom(zoom-.25);}
    if(e.key==='0'){e.preventDefault();fit();}
  });
  $('#fullscreen-view').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('#viewer-card').requestFullscreen();}catch{document.dispatchEvent(new CustomEvent('viewer-message',{detail:'Full-screen viewing is unavailable in this browser.'}));}});
  document.addEventListener('fullscreenchange',()=>{$('#fullscreen-view').setAttribute('aria-label',document.fullscreenElement?'Exit full-screen viewer':'Enter full-screen viewer');fit(false);});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&document.fullscreenElement===$('#viewer-card'))document.exitFullscreen().catch(()=>{});});
  if(!document.fullscreenEnabled)$('#fullscreen-view').hidden=true;
  $('#toggle-overlay').addEventListener('click',()=>{showOverlay=!showOverlay;comparing=false;render();});
  $('#compare-original').addEventListener('click',()=>{comparing=!comparing;render();});
  $('#overlay-opacity').addEventListener('input',e=>{overlay.style.opacity=Number(e.target.value)/100;$('#opacity-value').textContent=`${e.target.value}%`;});
  function clearOverlay(){hasOverlay=false;comparing=false;showOverlay=true;overlay.hidden=true;$('#overlay-controls').hidden=true;$('#compare-original').hidden=true;overlay.getContext('2d').clearRect(0,0,640,640);render();}
  return {
    reset(){ready=false;zoom=1;x=0;y=0;drag=null;clearOverlay();},clearOverlay,
    setOverlay(mask,boxes=[]){
      const ctx=overlay.getContext('2d');ctx.clearRect(0,0,640,640);ctx.imageSmoothingEnabled=false;ctx.drawImage(mask,0,0,640,640);ctx.strokeStyle='#ffc062';ctx.lineWidth=2;ctx.setLineDash([8,5]);
      for(const b of boxes)if([b.x,b.y,b.width,b.height].every(Number.isFinite))ctx.strokeRect(b.x*640,b.y*640,b.width*640,b.height*640);
      hasOverlay=true;showOverlay=true;comparing=false;$('#overlay-opacity').value='100';$('#opacity-value').textContent='100%';overlay.style.opacity=1;$('#overlay-controls').hidden=false;$('#compare-original').hidden=false;render();
    }
  };
}
