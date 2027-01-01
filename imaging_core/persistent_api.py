"""Separate local research API; not a production patient-data service."""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, HTMLResponse
from pathlib import Path
from pydantic import BaseModel
from PIL import Image
import io
from .study_store import StudyStore
from .workstation import render_slice
from .geometry_tools import mask_metrics, surface, compare_masks
class Study(BaseModel):
    volume:list[list[list[float]]]
    spacing:list[float]
class Draft(BaseModel):
    text:str

class Analysis(BaseModel):
    region:str
    modality:str
    preparation:str

def create_app(path, registry=None, *, webhook_secret=None):
    app=FastAPI(title='Persistent research imaging API'); store=StudyStore(path)
    @app.get("/",response_class=HTMLResponse)
    def workstation():
        return Path(__file__).with_name("workstation_ui.html").read_text(encoding="utf-8")
    @app.post('/v1/studies')
    def create(req:Study):
        try: return {'study_id':store.add(req.volume,req.spacing),'clinical_enabled':False}
        except ValueError as e: raise HTTPException(422,str(e)) from e
    @app.get('/v1/studies/{key}')
    def metadata(key:str):
        try: a,s=store.get(key); return {'study_id':key,'shape':list(a.shape),'spacing_mm':s}
        except KeyError: raise HTTPException(404,'Study not found')
    @app.get('/v1/studies/{key}/slice')
    def slice_view(key:str,axis:int=0,index:int=0,center:float=0,width:float=400,overlay:bool=False,target:str=""):
        try:
            a,_=store.get(key); b=io.BytesIO(); Image.fromarray(render_slice(a,axis,index,center,width,(store.target(key,target) if target else store.mask(key)) if overlay else None)).save(b,format='PNG'); return Response(b.getvalue(),media_type='image/png')
        except KeyError: raise HTTPException(404,'Study not found')
        except (ValueError,IndexError): raise HTTPException(422,'Invalid view')
    @app.get('/v1/studies/{key}/patient-slice')
    def patient_slice(key:str,plane:str='axial',position_mm:float|None=None,pixel_mm:float=1.,center:float=0,width:float=400,overlay:bool=False,target:str=''):
        from .patient_reslice import reslice
        import json
        try:
            a,_=store.get(key); g=store.geometry(key)
            if g is None: raise ValueError('Patient geometry required')
            m=(store.target(key,target) if target else store.mask(key)) if overlay else None
            x,y,valid,meta=reslice(a,g,plane,position_mm,pixel_mm,m)
            rgb=render_slice(x[None],0,0,center,width,None if y is None else y[None]); rgb[~valid]=0
            b=io.BytesIO(); Image.fromarray(rgb).save(b,format='PNG')
            return Response(b.getvalue(),media_type='image/png',headers={'X-Patient-Geometry':json.dumps(meta)})
        except KeyError: raise HTTPException(404,'Study or target not found')
        except ValueError as e: raise HTTPException(422,str(e))
    @app.post('/v1/studies/{key}/drafts')
    def save(key:str,req:Draft):
        try: return {'draft_id':store.save_draft(key,req.text)}
        except KeyError: raise HTTPException(404,'Study not found')
    @app.get('/v1/drafts/{rid}')
    def draft(rid:str):
        try: return store.draft(rid)
        except KeyError: raise HTTPException(404,'Draft not found')
    @app.post('/v1/studies/{key}/mask')
    def put_mask(key:str,req:dict):
        try: store.save_mask(key,req.get('mask')); return {'saved':True}
        except KeyError: raise HTTPException(404,'Study not found')
        except ValueError: raise HTTPException(422,'Invalid mask')
    @app.get('/v1/studies/{key}/metrics')
    def metrics(key:str):
        try:
            _,s=store.get(key); m=store.mask(key)
            if m is None: raise HTTPException(404,'No mask')
            return mask_metrics(m,s)
        except KeyError: raise HTTPException(404,'Study not found')
    @app.get('/v1/studies/{key}/surface')
    def mesh(key:str):
        try:
            _,s=store.get(key); m=store.mask(key)
            if m is None: raise HTTPException(404,'No mask')
            return surface(m,s)
        except KeyError: raise HTTPException(404,'Study not found')
        except ValueError as e: raise HTTPException(422,str(e))
        except ImportError: raise HTTPException(503,'Surface dependency unavailable')
    @app.get('/v1/studies/{key}/compare/{other}')
    def compare(key:str,other:str):
        try:
            _,s=store.get(key); _,t=store.get(other); a=store.mask(key); b=store.mask(other)
            if a is None or b is None: raise HTTPException(404,'Both masks required')
            return compare_masks(a,s,b,t)
        except KeyError: raise HTTPException(404,'Study not found')
    @app.get('/v1/studies')
    def list_studies():
        with store.connection() as db:
            return {'studies':[r[0] for r in db.execute('SELECT id FROM studies ORDER BY rowid DESC LIMIT 200')]}
    @app.post('/v1/import/{kind}')
    async def import_study(kind:str,request:Request):
        from .ingestion import decode_upload, MAX_BYTES
        from starlette.datastructures import UploadFile
        try:
            length=int(request.headers.get('content-length','0'))
            if length<=0 or length>MAX_BYTES: raise HTTPException(413,'Bounded content length required')
            async with request.form(max_files=512,max_fields=1) as form:
                files=[]; remaining=MAX_BYTES
                for f in form.getlist('files'):
                    if not isinstance(f,UploadFile): raise ValueError('Expected files')
                    data=await f.read(remaining+1); remaining-=len(data)
                    if remaining<0: raise HTTPException(413,'Upload too large')
                    files.append((f.filename or '',data))
                a,s,g=decode_upload(files,kind,with_geometry=True)
                return {'study_id':store.add(a,s,g),'clinical_enabled':False}
        except HTTPException: raise
        except ImportError: raise HTTPException(503,'Medical format dependency unavailable')
        except Exception: raise HTTPException(422,'Unsupported or invalid medical image series')
    @app.post('/v1/studies/{key}/register/{other}')
    def register(key:str,other:str,method:str="translation"):
        from .spatial_upgrade import register_translation
        import numpy as np
        try:
            a,s=store.get(key); b,t=store.get(other)
            if not np.allclose(s,t): raise ValueError('Matching spacing required')
            g,h=store.geometry(key),store.geometry(other)
            if (g is None)!=(h is None) or (g is not None and not np.allclose(g,h,atol=1e-4)): raise ValueError('Matching patient-space grids required')
            field=None
            if method == 'translation': aligned,info=register_translation(a,b,s)
            elif method == 'affine':
                from .registration import automatic_affine
                aligned,info=automatic_affine(a,b)
            elif method == 'deformable':
                from .registration import deformable
                aligned,info,field=deformable(a,b,return_field=True)
            else: raise ValueError('Unknown registration method')
            return {'study_id':store.add(aligned,s,g,registration=dict(info,fixed_id=key,moving_id=other,method=method,coordinate_system='fixed_to_moving_voxel'),field=field),'registration':info,'clinical_enabled':False}
        except KeyError: raise HTTPException(404,'Study not found')
        except ValueError as e: raise HTTPException(422,str(e))
    @app.get('/v1/studies/{key}/registration')
    def registration_history(key:str):
        try: return store.registration(key)
        except KeyError: raise HTTPException(404,'Registration not found')
    @app.get('/v1/studies/{key}/displacement')
    def displacement(key:str):
        try: return Response(store.displacement(key),media_type='application/octet-stream')
        except KeyError: raise HTTPException(404,'Displacement not found')
    @app.post('/v1/studies/{key}/measure')
    def measure(key:str,req:dict):
        from .patient_geometry import measure_points
        try:
            a,s=store.get(key)
            return measure_points(req['a'],req['b'],a.shape,s,store.geometry(key))
        except KeyError: raise HTTPException(404,'Study or points not found')
        except (ValueError,TypeError): raise HTTPException(422,'Invalid measurement')
    @app.post('/v1/studies/{key}/analyze')
    def analysis(key:str,req:Analysis):
        from .adaptive import analyze
        import numpy as np
        try:
            a,s=store.get(key)
            if registry is None or not registry.candidates(req.region,req.modality,req.preparation):
                raise HTTPException(503,'No evaluated compatible research models configured')
            maps,_,result=analyze(a,s,registry,region=req.region,modality=req.modality,preparation=req.preparation,workers=1)
            if not maps: raise HTTPException(503,'No successful model outputs')
            mask=np.zeros(a.shape,dtype=bool)
            for labels in maps.values(): mask |= labels>0
            store.save_targets(key,{str(name):labels>0 for name,labels in maps.items()},save_union=True)
            return dict(result,study_id=key,overlay='union_of_successful_targets')
        except KeyError: raise HTTPException(404,'Study not found')
        except ValueError as e: raise HTTPException(422,str(e))
    @app.get('/v1/studies/{key}/targets')
    def targets(key:str):
        try: return {'targets':store.targets(key)}
        except KeyError: raise HTTPException(404,'Study not found')
    @app.get('/v1/studies/{key}/geometry')
    def geometry(key:str):
        try: return {'voxel_to_ras_mm':store.geometry(key)}
        except KeyError: raise HTTPException(404,'Study not found')
    @app.post('/v1/studies/{key}/structured-report')
    def report(key:str,req:dict):
        from .report_templates import structured_report
        try:
            _,spacing=store.get(key)
            findings=[{'finding':name,'source':'stored research mask','volume_ml':mask_metrics(store.target(key,name),spacing)['volume_mm3']/1000} for name in store.targets(key)]
            return structured_report(key,req.get('region','general'),{'findings':findings})
        except KeyError: raise HTTPException(404,'Study not found')
        except ValueError as e: raise HTTPException(422,str(e))
    from .report_versions import ReportVersions
    versions=ReportVersions(store)
    @app.post('/v1/studies/{key}/report-versions')
    def save_version(key:str,req:dict):
        try:
            parent=req.get('parent')
            report=versions.get(parent)['report'] if parent else report_for_version(key,req)
            return {'version_id':versions.save(key,report,req.get('text',''),parent)}
        except KeyError: raise HTTPException(404,'Study or version not found')
        except (ValueError,TypeError): raise HTTPException(422,'Invalid report revision')
    def report_for_version(key,req):
        from .report_templates import structured_report
        import hashlib
        _,spacing=store.get(key)
        findings=[]; hashes=[]
        for name in store.targets(key):
            mask=store.target(key,name)
            findings.append({'finding':name,'source':'stored research mask','volume_ml':mask_metrics(mask,spacing)['volume_mm3']/1000})
            hashes.append(hashlib.sha256(mask.tobytes()).hexdigest())
        result=structured_report(key,req.get('region','general'),{'findings':findings})
        for f,h in zip(result['findings'],hashes): f['mask_sha256']=h
        return result
    @app.get('/v1/report-versions/{key}')
    def get_version(key:str):
        try: return versions.get(key)
        except KeyError: raise HTTPException(404,'Version not found')
        except ValueError: raise HTTPException(409,'Snapshot integrity failure')
    @app.get('/v1/studies/{key}/report-versions')
    def list_versions(key:str):
        try:
            store.get(key)
            with store.connection() as db:
                ids=[r[0] for r in db.execute('SELECT id FROM report_versions WHERE study_id=? ORDER BY rowid DESC',(key,))]
            return [{'id':v['id'],'parent':v['parent'],'created_at':v['created_at']} for v in map(versions.get,ids)]
        except KeyError: raise HTTPException(404,'Study or version not found')
        except ValueError: raise HTTPException(409,'Snapshot integrity failure')
    @app.get('/v1/report-versions/{key}/preview')
    def preview(key:str,axis:int=0,index:int=0,center:float=0,width:float=400,evidence_id:str=''):
        import numpy as np
        try:
            a=np.load(io.BytesIO(versions.evidence(key,'source-volume')),allow_pickle=False)
            mask=None
            if evidence_id:
                if evidence_id in ('source-volume','source-geometry'): raise ValueError('Select mask evidence')
                mask=np.load(io.BytesIO(versions.evidence(key,evidence_id)),allow_pickle=False)
            b=io.BytesIO(); Image.fromarray(render_slice(a,axis,index,center,width,mask)).save(b,format='PNG')
            return Response(b.getvalue(),media_type='image/png',headers={'Cache-Control':'no-store'})
        except KeyError: raise HTTPException(404,'Evidence not found')
        except (ValueError,IndexError): raise HTTPException(422,'Invalid preview or evidence')
    @app.post('/v1/report-comparisons')
    def compare_versions(req:dict):
        from .report_comparison import compare_reports
        try:
            current=versions.get(req['current_version'])
            prior=versions.get(req['prior_version'])
            return dict(compare_reports(current['report'],prior['report']),current_version=current['id'],prior_version=prior['id'])
        except KeyError: raise HTTPException(404,'Version not found or missing identifier')
        except (ValueError,TypeError): raise HTTPException(422,'Invalid comparison')
    @app.get('/v1/report-versions/{key}/evidence/{evidence_id}')
    def archived_evidence(key:str,evidence_id:str):
        try: return Response(versions.evidence(key,evidence_id),media_type='application/octet-stream')
        except KeyError: raise HTTPException(404,'Evidence not found')
        except ValueError: raise HTTPException(409,'Evidence integrity failure')
    from .report_review import Reviews
    from .report_priority import prioritize
    reviews=Reviews(versions)
    @app.post('/v1/report-versions/{key}/review')
    def submit_review(key:str,req:dict):
        try: return reviews.submit(key,req.get('reviewer'),req.get('decision'),req.get('notes'))
        except KeyError: raise HTTPException(404,'Version not found')
        except ValueError as e: raise HTTPException(409,str(e))
    @app.get('/v1/report-versions/{key}/review')
    def get_review(key:str):
        try: return reviews.get(key)
        except KeyError: raise HTTPException(404,'Review not found')
        except ValueError: raise HTTPException(409,'Review integrity failure')
    @app.get('/v1/report-versions/{key}/priority')
    def priority(key:str):
        try: return prioritize(versions.get(key)['report'])
        except KeyError: raise HTTPException(404,'Version not found')
        except ValueError: raise HTTPException(409,'Snapshot integrity failure')
    @app.get('/v1/report-versions/{key}/export/{format}')
    def export_report(key:str,format:str):
        from . import report_export as exports
        try:
            snapshot=versions.get(key)
            if format not in ('pdf','fhir','dicom-sr'): raise HTTPException(404,'Unsupported export')
            for evidence_id in snapshot.get('evidence_manifest',{}): versions.evidence(key,evidence_id)
            if format=='fhir': return exports.fhir(snapshot)
            data,media,ext=(exports.pdf(snapshot),'application/pdf','pdf') if format=='pdf' else (exports.dicom_sr(snapshot),'application/dicom','dcm')
            return Response(data,media_type=media,headers={'Content-Disposition':f'attachment; filename="research-{key}.{ext}"','Cache-Control':'no-store'})
        except KeyError: raise HTTPException(404,'Version or evidence not found')
        except ValueError: raise HTTPException(409,'Export integrity failure')
        except ImportError: raise HTTPException(503,'Export dependency unavailable')
    from .referrals import mount
    mount(app,store,versions)
    if webhook_secret is not None:
        from .webhook_receiver import mount_inbox
        mount_inbox(app,path,webhook_secret)
    return app
