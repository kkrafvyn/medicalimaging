"""Research API status and architecture inventory; no unvalidated inference."""
from fastapi import FastAPI
app=FastAPI(title="Medical Imaging Research Platform",version="0.1.0")
@app.get("/health")
def health():
    return {"status":"ok","research_only":True,"clinical_use":False}
@app.get("/v1/capabilities")
def capabilities():
    from api.research_vision import availability
    return {"tasks":["single_label","multi_label","segmentation","detection","instance_segmentation","multimodal_classification"],"inference_available":False,"anatomy_identification_available":False,"localization_available":False,"reason":"Reviewed model deployment required",**availability()}

@app.get("/v1/models")
def model_status():
    """Publish non-sensitive evaluation receipts, never enable a model from a receipt."""
    import json
    from pathlib import Path
    data=json.loads((Path(__file__).parent/"data"/"model-status.json").read_text(encoding="utf-8"))
    return {"models":data.get("models",[]),"training_available":False,"research_only":True,"clinical_use":False}

from fastapi import Depends, Request, HTTPException
from api.security import authorize
from api.image_validation import inspect, MAX_BYTES
from api.audit import record
from PIL import Image

@app.post("/v1/images/inspect", dependencies=[Depends(authorize)])
async def inspect_image(request: Request):
    if request.headers.get("content-type","").split(";")[0] not in ("image/png","image/jpeg"):
        raise HTTPException(415,"PNG or JPEG required")
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>MAX_BYTES:
            record("image_inspection","too_large")
            raise HTTPException(413,"Image too large")
        data.extend(chunk)
    try:
        result=inspect(data)
    except (ValueError,OSError,Image.DecompressionBombError):
        record("image_inspection","rejected")
        raise HTTPException(422,"Invalid image")
    record("image_inspection","accepted")
    return {"research_only":True,**result}

@app.post("/v1/images/analyze", dependencies=[Depends(authorize)])
async def analyze_research_image(request: Request):
    """Explicitly opted-in experimental outputs; never a clinical diagnosis."""
    import io
    from starlette.concurrency import run_in_threadpool
    from api.research_vision import analyze, availability
    if request.headers.get("x-research-mode") != "experimental":
        raise HTTPException(400,"Explicit experimental research opt-in required")
    if not availability()["experimental_anatomy"]:
        raise HTTPException(503,"Experimental models are not available")
    if request.headers.get("content-type","").split(";")[0] not in ("image/png","image/jpeg"):
        raise HTTPException(415,"PNG or JPEG required")
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>MAX_BYTES:
            raise HTTPException(413,"Image too large")
        data.extend(chunk)
    try:
        metadata=inspect(data)
        with Image.open(io.BytesIO(data)) as source:
            from api.research_vision import oriented_rgb
            image=oriented_rgb(source)
        metadata.update(width=image.width,height=image.height)
        result=await run_in_threadpool(analyze,image)
    except (ValueError,OSError,Image.DecompressionBombError):
        record("research_analysis","rejected")
        raise HTTPException(422,"Could not analyze this image")
    record("research_analysis","completed")
    return {**metadata,**result}
