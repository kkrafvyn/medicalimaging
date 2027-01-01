"""Append-only research report snapshots with content integrity checks."""
import hashlib,json,uuid
from .report_evidence import capture
from datetime import datetime,timezone

def canonical(body):
    return json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False)

def digest(body):
    return hashlib.sha256(canonical(body).encode()).hexdigest()

class ReportVersions:
    def __init__(self,store):
        self.store=store
        with store.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS report_versions(id TEXT PRIMARY KEY, study_id TEXT NOT NULL, parent TEXT UNIQUE, body TEXT NOT NULL, hash TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS report_evidence(version_id TEXT, evidence_id TEXT, payload BLOB NOT NULL, hash TEXT NOT NULL, PRIMARY KEY(version_id,evidence_id))')
    def save(self,study_id,report,text='',parent=None,*,referral_id=None):
        self.store.get(study_id)
        if report.get('study_id')!=study_id or report.get('clinical_enabled') is not False or not isinstance(text,str) or len(text)>50000: raise ValueError('Invalid research report')
        key=uuid.uuid4().hex
        body={'id':key,'study_id':study_id,'parent':parent,'created_at':datetime.now(timezone.utc).isoformat(),'report':report,'text':text,'clinical_enabled':False,'review_required':True}
        with self.store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            if referral_id is not None:
                if parent is not None: raise ValueError('Referral snapshot cannot be revision')
                db.execute('CREATE TABLE IF NOT EXISTS referral_snapshots(referral_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, study_id TEXT NOT NULL)')
                existing=db.execute('SELECT version_id,study_id FROM referral_snapshots WHERE referral_id=?',(referral_id,)).fetchone()
                if existing:
                    if existing[1]!=study_id: raise ValueError('Referral study mismatch')
                    return existing[0]
            if parent is not None:
                row=db.execute('SELECT study_id,hash,body FROM report_versions WHERE id=?',(parent,)).fetchone()
                if row is None or row[0]!=study_id or digest(json.loads(row[2]))!=row[1]: raise ValueError('Invalid parent')
                if db.execute('SELECT 1 FROM report_versions WHERE parent=?',(parent,)).fetchone(): raise ValueError('Parent already superseded')
                body['parent_hash']=row[1]
            if parent is None:
                evidence=capture(db,study_id,report)
            else:
                previous=json.loads(row[2])
                if report!=previous['report']: raise ValueError('Revision must preserve source findings')
                evidence=db.execute('SELECT evidence_id,payload,hash FROM report_evidence WHERE version_id=?',(parent,)).fetchall()
                if previous.get('evidence_manifest',{})!={e:h for e,_,h in evidence} or any(hashlib.sha256(b).hexdigest()!=h for _,b,h in evidence): raise ValueError('Parent evidence unavailable or corrupt')
            body['evidence_manifest']={e:h for e,_,h in evidence}
            db.executemany('INSERT INTO report_evidence VALUES(?,?,?,?)',[(key,e,b,h) for e,b,h in evidence])
            db.execute('INSERT INTO report_versions VALUES(?,?,?,?,?)',(key,study_id,parent,canonical(body),digest(body)))
            if referral_id is not None: db.execute("INSERT INTO referral_snapshots VALUES(?,?,?)",(referral_id,key,study_id))
        return key
    def get(self,key):
        with self.store.connection() as db:
            row=db.execute('SELECT body,hash FROM report_versions WHERE id=?',(key,)).fetchone()
        if row is None: raise KeyError(key)
        body=json.loads(row[0])
        if digest(body)!=row[1]: raise ValueError('Snapshot integrity failure')
        return dict(body,sha256=row[1])

    def evidence(self,key,evidence_id):
        body=self.get(key)
        expected=body.get('evidence_manifest',{}).get(evidence_id)
        if expected is None: raise KeyError(evidence_id)
        with self.store.connection() as db:
            row=db.execute('SELECT payload,hash FROM report_evidence WHERE version_id=? AND evidence_id=?',(key,evidence_id)).fetchone()
        if row is None or row[1]!=expected or hashlib.sha256(row[0]).hexdigest()!=expected: raise ValueError('Evidence integrity failure')
        return row[0]
