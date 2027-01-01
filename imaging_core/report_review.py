"""Research-only review records, not authenticated clinical signatures."""
from datetime import datetime, timezone
import json, hashlib
from .report_versions import digest, canonical

class Reviews:
    def __init__(self, versions):
        self.versions=versions
        with versions.store.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS report_reviews(version_id TEXT PRIMARY KEY, body TEXT NOT NULL, hash TEXT NOT NULL)')
    def submit(self,key,reviewer,decision,notes):
        if decision not in ('research_accepted','changes_requested') or not isinstance(reviewer,str) or not reviewer.strip() or len(reviewer)>200 or not isinstance(notes,str) or not notes.strip() or len(notes)>10000:
            raise ValueError('Invalid research review')
        with self.versions.store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT body,hash FROM report_versions WHERE id=?',(key,)).fetchone()
            if not row: raise KeyError(key)
            snapshot=json.loads(row[0])
            if digest(snapshot)!=row[1]: raise ValueError('Invalid snapshot')
            if db.execute('SELECT 1 FROM report_versions WHERE parent=?',(key,)).fetchone(): raise ValueError('Superseded version')
            evidence=db.execute('SELECT evidence_id,payload,hash FROM report_evidence WHERE version_id=?',(key,)).fetchall()
            if snapshot.get('evidence_manifest')!={e:h for e,_,h in evidence} or any(hashlib.sha256(b).hexdigest()!=h for _,b,h in evidence): raise ValueError('Invalid evidence')
            if not {'source-volume','source-geometry'} <= set(snapshot['evidence_manifest']): raise ValueError('Source evidence missing')
            if db.execute('SELECT 1 FROM report_reviews WHERE version_id=?',(key,)).fetchone(): raise ValueError('Already reviewed; create a revision')
            body=dict(version_id=key,report_hash=row[1],reviewer=reviewer.strip(),decision=decision,notes=notes,created_at=datetime.now(timezone.utc).isoformat(),clinical_enabled=False,identity_verified=False)
            db.execute('INSERT INTO report_reviews VALUES(?,?,?)',(key,canonical(body),digest(body)))
        return body
    def get(self,key):
        version=self.versions.get(key)
        with self.versions.store.connection() as db:
            row=db.execute('SELECT body,hash FROM report_reviews WHERE version_id=?',(key,)).fetchone()
            superseded=bool(db.execute('SELECT 1 FROM report_versions WHERE parent=?',(key,)).fetchone())
        if not row: raise KeyError(key)
        body=json.loads(row[0])
        if digest(body)!=row[1] or body['report_hash']!=version['sha256']: raise ValueError('Review integrity failure')
        return dict(body,superseded=superseded)
