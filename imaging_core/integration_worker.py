"""Durable single-host research worker with bounded retries and lease fencing."""
import time, uuid
from .referrals import now

class Worker:
    def __init__(self, referrals, processor, *, attempts=3, lease=300):
        if attempts<1 or lease<=0: raise ValueError('Invalid worker configuration')
        self.r,self.processor,self.attempts,self.lease=referrals,processor,attempts,lease
        with self.r.store.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS integration_work(id TEXT PRIMARY KEY, attempts INTEGER NOT NULL, lease REAL NOT NULL, owner TEXT NOT NULL, available REAL NOT NULL)')
    def run_once(self):
        t=time.time(); owner=uuid.uuid4().hex
        with self.r.store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("UPDATE referrals SET state='failed',updated=? WHERE state='running' AND id IN (SELECT id FROM integration_work WHERE lease<=? AND attempts>=?)",(now(),t,self.attempts))
            row=db.execute("SELECT r.id,COALESCE(w.attempts,0) FROM referrals r LEFT JOIN integration_work w ON r.id=w.id WHERE (r.state='queued' AND COALESCE(w.available,0)<=?) OR (r.state='running' AND w.lease<=? AND w.attempts<?) ORDER BY r.updated LIMIT 1",(t,t,self.attempts)).fetchone()
            if not row:return None
            key,n=row
            db.execute('INSERT OR REPLACE INTO integration_work VALUES(?,?,?,?,?)',(key,n+1,t+self.lease,owner,t))
            db.execute("UPDATE referrals SET state='running',updated=? WHERE id=?",(now(),key))
        try:
            job=self.r.get(key); report_id=self.processor(job)
            snapshot=self.r.versions.get(report_id)
            from .report_export import fhir
            if snapshot['study_id']!=job['study_id']: raise ValueError('Study mismatch')
            fhir(snapshot)
            for e in snapshot.get('evidence_manifest',{}): self.r.versions.evidence(report_id,e)
            state='completed'
        except Exception:
            report_id=None; state='failed' if n+1>=self.attempts else 'queued'
        with self.r.store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM integration_work WHERE id=? AND owner=? AND lease>?',(key,owner,time.time())).fetchone(): return None
            db.execute("UPDATE referrals SET state=?,report_id=?,updated=? WHERE id=? AND state='running'",(state,report_id,now(),key))
            db.execute('UPDATE integration_work SET available=?,lease=0 WHERE id=?',(time.time()+min(60,2**(n+1)),key))
        return self.r.get(key)
