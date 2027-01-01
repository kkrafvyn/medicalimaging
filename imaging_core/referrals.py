"""Local research referral exchange; no patient identifiers or clinical authorization."""
import re, uuid, json
from datetime import datetime, timezone
from .report_export import fhir

def token(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',value):
        raise ValueError('Invalid opaque identifier')
    return value

def now(): return datetime.now(timezone.utc).isoformat()

class Referrals:
    def __init__(self,store,versions):
        self.store,self.versions=store,versions
        with store.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS referrals(id TEXT PRIMARY KEY, external_id TEXT UNIQUE NOT NULL, study_id TEXT NOT NULL, state TEXT NOT NULL, report_id TEXT, updated TEXT NOT NULL)')
    def submit(self,external_id,study_id):
        token(external_id); token(study_id)
        with self.store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM studies WHERE id=?',(study_id,)).fetchone(): raise KeyError(study_id)
            row=db.execute('SELECT id,study_id FROM referrals WHERE external_id=?',(external_id,)).fetchone()
            if row:
                if row[1]!=study_id: raise ValueError('Referral identifier conflict')
                key=row[0]
            else:
                key=uuid.uuid4().hex
                db.execute('INSERT INTO referrals VALUES(?,?,?,?,?,?)',(key,external_id,study_id,'queued',None,now()))
        return self.get(key)
    def get(self,key):
        with self.store.connection() as db:
            row=db.execute('SELECT * FROM referrals WHERE id=?',(key,)).fetchone()
        if not row: raise KeyError(key)
        return dict(zip(('id','external_id','study_id','state','report_id','updated_at'),row),clinical_enabled=False)
    def transition(self,key,expected,target,report_id=None):
        allowed={('queued','running'),('queued','cancelled'),('running','failed'),('running','completed')}
        if (expected,target) not in allowed: raise ValueError('Invalid transition')
        job=self.get(key)
        if target=='completed':
            token(report_id); snapshot=self.versions.get(report_id)
            if snapshot['study_id']!=job['study_id']: raise ValueError('Report belongs to another study')
            fhir(snapshot)
            for evidence in snapshot.get('evidence_manifest',{}): self.versions.evidence(report_id,evidence)
        elif report_id is not None: raise ValueError('Unexpected report identifier')
        with self.store.connection() as db:
            result=db.execute('UPDATE referrals SET state=?,report_id=?,updated=? WHERE id=? AND state=?',(target,report_id,now(),key,expected))
            if result.rowcount!=1: raise ValueError('Referral state conflict')
        return self.get(key)
    def result(self,key):
        job=self.get(key)
        if job['state']!='completed': raise ValueError('Result not ready')
        snapshot=self.versions.get(job['report_id'])
        for evidence in snapshot.get('evidence_manifest',{}): self.versions.evidence(job['report_id'],evidence)
        return {'referral':job,'report':fhir(snapshot)}

def mount(app,store,versions):
    from fastapi import HTTPException
    from pydantic import BaseModel
    class Submit(BaseModel):
        external_id:str
        study_id:str
    class Transition(BaseModel):
        expected:str
        target:str
        report_id:str|None=None
    service=Referrals(store,versions)
    def call(fn,*args):
        try: return fn(*args)
        except KeyError: raise HTTPException(404,'Referral, study or report not found')
        except ValueError as exc: raise HTTPException(409,str(exc))
    @app.post('/v1/integration/referrals')
    def submit(req:Submit): return call(service.submit,req.external_id,req.study_id)
    @app.get('/v1/integration/referrals/{key}')
    def get(key:str): return call(service.get,key)
    @app.post('/v1/integration/referrals/{key}/transition')
    def transition(key:str,req:Transition): return call(service.transition,key,req.expected,req.target,req.report_id)
    @app.get('/v1/integration/referrals/{key}/result')
    def result(key:str): return call(service.result,key)
