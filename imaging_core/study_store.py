"""Local research-only persistence; use synthetic or approved deidentified inputs."""
import sqlite3, json, io, uuid
from contextlib import contextmanager
import numpy as np
class StudyStore:
    def __init__(self,path):
        self.path=str(path)
        with self.connection() as db:
            db.executescript('CREATE TABLE IF NOT EXISTS studies(id TEXT PRIMARY KEY, volume BLOB, spacing TEXT); CREATE TABLE IF NOT EXISTS masks(study_id TEXT PRIMARY KEY, mask BLOB); CREATE TABLE IF NOT EXISTS drafts(id TEXT PRIMARY KEY, study_id TEXT, body TEXT);')
    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path)
        try:
            with db: yield db
        finally: db.close()
    def add(self,volume,spacing,affine=None,*,registration=None,field=None):
        a=np.asarray(volume,dtype=np.float32); s=np.asarray(spacing,dtype=float)
        if a.ndim!=3 or not a.size or a.size>16000000 or not np.isfinite(a).all() or s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any(): raise ValueError('Invalid volume geometry')
        b=io.BytesIO(); np.save(b,a,allow_pickle=False); key=uuid.uuid4().hex
        with self.connection() as db:
            db.execute('INSERT INTO studies VALUES(?,?,?)',(key,b.getvalue(),json.dumps(s.tolist())))
            if affine is not None:
                g=np.asarray(affine,float)
                if g.shape!=(4,4) or not np.isfinite(g).all() or not np.allclose(g[3],[0,0,0,1]) or not np.allclose(np.linalg.norm(g[:3,:3],axis=0),s) or abs(np.linalg.det(g[:3,:3]))<1e-10: raise ValueError('Invalid geometry')
                db.execute('CREATE TABLE IF NOT EXISTS geometry(study_id TEXT PRIMARY KEY, affine TEXT)')
                db.execute('INSERT INTO geometry VALUES(?,?)',(key,json.dumps(g.tolist())))
            if registration is not None:
                db.execute('CREATE TABLE IF NOT EXISTS registrations(study_id TEXT PRIMARY KEY, metadata TEXT, field BLOB)')
                for source in (registration['fixed_id'],registration['moving_id']):
                    if not db.execute('SELECT 1 FROM studies WHERE id=?',(source,)).fetchone(): raise KeyError(source)
                payload=None
                if field is not None:
                    f=np.asarray(field,dtype=np.float32)
                    if f.shape!=(3,*a.shape) or not np.isfinite(f).all(): raise ValueError('Invalid displacement field')
                    buf=io.BytesIO(); np.save(buf,f,allow_pickle=False); payload=buf.getvalue()
                db.execute('INSERT INTO registrations VALUES(?,?,?)',(key,json.dumps(registration,allow_nan=False),payload))
        return key
    def get(self,key):
        with self.connection() as db: row=db.execute('SELECT volume,spacing FROM studies WHERE id=?',(key,)).fetchone()
        if row is None: raise KeyError(key)
        return np.load(io.BytesIO(row[0]),allow_pickle=False),json.loads(row[1])
    def save_draft(self,key,body):
        self.get(key); record={'study_id':key,'status':'research_draft','clinical_enabled':False,'review_required':True,'text':str(body)}; rid=uuid.uuid4().hex
        with self.connection() as db: db.execute('INSERT INTO drafts VALUES(?,?,?)',(rid,key,json.dumps(record)))
        return rid
    def draft(self,rid):
        with self.connection() as db: row=db.execute('SELECT body FROM drafts WHERE id=?',(rid,)).fetchone()
        if row is None: raise KeyError(rid)
        return json.loads(row[0])

    def save_mask(self,key,mask):
        a,_=self.get(key); m=np.asarray(mask)
        if m.shape!=a.shape or not np.isin(m,[0,1]).all(): raise ValueError('Invalid mask')
        b=io.BytesIO(); np.save(b,m.astype(np.uint8),allow_pickle=False)
        with self.connection() as db: db.execute('INSERT OR REPLACE INTO masks VALUES(?,?)',(key,b.getvalue()))
    def mask(self,key):
        with self.connection() as db: row=db.execute('SELECT mask FROM masks WHERE study_id=?',(key,)).fetchone()
        return np.load(io.BytesIO(row[0]),allow_pickle=False) if row else None

    def save_geometry(self,key,affine):
        self.get(key); a=np.asarray(affine,float)
        if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-10: raise ValueError('Invalid geometry')
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS geometry(study_id TEXT PRIMARY KEY, affine TEXT)')
            db.execute('INSERT OR REPLACE INTO geometry VALUES(?,?)',(key,json.dumps(a.tolist())))
    def geometry(self,key):
        self.get(key)
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS geometry(study_id TEXT PRIMARY KEY, affine TEXT)')
            row=db.execute('SELECT affine FROM geometry WHERE study_id=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None
    def save_targets(self,key,maps,save_union=False):
        a,_=self.get(key); records=[]; union=np.zeros(a.shape,dtype=np.uint8)
        for name,mask in maps.items():
            m=np.asarray(mask)
            if not isinstance(name,str) or not name or m.shape!=a.shape or not np.isin(m,[0,1]).all(): raise ValueError('Invalid target mask')
            b=io.BytesIO(); np.save(b,m.astype(np.uint8),allow_pickle=False); records.append((key,name,b.getvalue())); union |= m.astype(np.uint8)
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS targets(study_id TEXT, name TEXT, mask BLOB, PRIMARY KEY(study_id,name))')
            db.execute('DELETE FROM targets WHERE study_id=?',(key,))
            db.executemany('INSERT INTO targets VALUES(?,?,?)',records)
            if save_union:
                b=io.BytesIO(); np.save(b,union,allow_pickle=False)
                db.execute('INSERT OR REPLACE INTO masks VALUES(?,?)',(key,b.getvalue()))
    def targets(self,key):
        self.get(key)
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS targets(study_id TEXT, name TEXT, mask BLOB, PRIMARY KEY(study_id,name))')
            return [r[0] for r in db.execute('SELECT name FROM targets WHERE study_id=? ORDER BY name',(key,))]
    def target(self,key,name):
        self.targets(key)
        with self.connection() as db: row=db.execute('SELECT mask FROM targets WHERE study_id=? AND name=?',(key,name)).fetchone()
        if row is None: raise KeyError(name)
        return np.load(io.BytesIO(row[0]),allow_pickle=False)

    def registration(self,key):
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS registrations(study_id TEXT PRIMARY KEY, metadata TEXT, field BLOB)')
            row=db.execute('SELECT metadata,field IS NOT NULL FROM registrations WHERE study_id=?',(key,)).fetchone()
        if row is None: raise KeyError(key)
        return dict(json.loads(row[0]),has_displacement=bool(row[1]))
    def displacement(self,key):
        self.registration(key)
        with self.connection() as db: row=db.execute('SELECT field FROM registrations WHERE study_id=?',(key,)).fetchone()
        if row[0] is None: raise KeyError(key)
        return row[0]
