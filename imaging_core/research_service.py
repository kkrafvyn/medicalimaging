"""Local research workstation API. No clinical serving or patient data."""
import io
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, HTMLResponse
from pydantic import BaseModel
from PIL import Image
import numpy as np
from .workstation import render_slice
from .reporting import draft_report

class ReportRequest(BaseModel):
    study_id: str
    findings: list[dict]

class SliceRequest(BaseModel):
    volume: list[list[list[float]]]
    axis: int = 0
    index: int = 0
    center: float = 0
    width: float = 400

app = FastAPI(title='Medical Imaging Research API', version='0.1.0')

@app.get('/v1/health')
def health():
    return {'status':'ok','clinical_enabled':False,'trained_models_verified':False}

@app.post('/v1/reports/draft')
def report(req: ReportRequest):
    try: return draft_report(req.study_id, {'findings':req.findings})
    except (ValueError, TypeError, KeyError) as exc: raise HTTPException(422, 'Invalid research findings') from exc

@app.post('/v1/view/slice')
def view(req: SliceRequest):
    try:
        volume=np.asarray(req.volume,dtype=np.float32)
        if volume.size>262144: raise ValueError('Demo size limit')
        rgb=render_slice(volume,req.axis,req.index,req.center,req.width)
        buf=io.BytesIO(); Image.fromarray(rgb).save(buf,format='PNG')
        return Response(buf.getvalue(),media_type='image/png')
    except (ValueError,TypeError,IndexError) as exc: raise HTTPException(422,'Invalid research volume or view') from exc

@app.get('/',response_class=HTMLResponse)
def workstation():
    return '''<!doctype html><html><meta charset="utf-8"><title>Research workstation</title><h1>Medical imaging research workstation</h1><p>Synthetic demo only. Not for patient data or diagnosis.</p><label>Plane <select id="axis"><option value="0">Axial</option><option value="1">Coronal</option><option value="2">Sagittal</option></select></label> <label>Slice <input id="idx" type="range" min="0" max="15" value="8"></label><p><img id="scan" width="320" height="320" alt="Synthetic volume slice"></p><button id="draft">Generate example draft</button><p><textarea id="report" rows="12" cols="70" aria-label="Editable research draft"></textarea></p><script>
const volume=Array.from({length:16},(_,z)=>Array.from({length:16},(_,y)=>Array.from({length:16},(_,x)=>(x-8)**2+(y-8)**2+(z-8)**2<25?150:-150)));
let previous; async function draw(){const r=await fetch('/v1/view/slice',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({volume,axis:+axis.value,index:+idx.value})});if(!r.ok)return; if(previous)URL.revokeObjectURL(previous);previous=URL.createObjectURL(await r.blob());scan.src=previous;}axis.onchange=idx.oninput=draw;draw();draft.onclick=async()=>{const r=await fetch('/v1/reports/draft',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({study_id:'synthetic-demo',findings:[]})});report.value=JSON.stringify(await r.json(),null,2);};</script></html>'''
