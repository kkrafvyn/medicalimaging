"""Internal research API; deploy behind authenticated private ingress."""
from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel
from uuid import UUID
import re

class Request(BaseModel):
    model: str
    input_key: str
    device: str = 'cpu'

def create_app(queue, allowed_models, *, token=None):
    # None retains the injected local-test factory; deployed entrypoint requires a secret.
    import hmac
    if token is not None and len(token)<32: raise ValueError('API token must have at least 32 characters')
    def authorize(authorization: str = Header(default=''), x_research_mode: str = Header(default='')):
        if token is not None:
            if not hmac.compare_digest(authorization, 'Bearer '+token):
                raise HTTPException(401, 'Authentication required')
            if x_research_mode!='experimental':
                raise HTTPException(400, 'Explicit experimental research opt-in required')
    app=FastAPI(title='Research inference queue')
    @app.get('/health')
    def health(): return dict(research_only=True,clinical_use=False)
    @app.post('/v1/jobs',status_code=202,dependencies=[Depends(authorize)])
    def submit(req: Request):
        if req.model not in allowed_models or req.device not in allowed_models[req.model] or not re.fullmatch(r'[a-f0-9]{64}',req.input_key):
            raise HTTPException(422,'Unsupported model, device or input digest')
        return {'id':str(queue.submit(req.model,req.input_key,req.device)),'research_only':True,'clinical_use':False}
    @app.get('/v1/jobs/{job}',dependencies=[Depends(authorize)])
    def status(job: UUID):
        row=queue.status(job)
        if row is None: raise HTTPException(404,'Unknown job')
        return dict(state=row[0],attempts=row[1],result_key=row[2],research_only=True,clinical_use=False)
    return app
