"""Persistent research result delivery; at-least-once, receiver deduplication required."""
import time, uuid, json
from .referrals import token

class DeliveryQueue:
    def __init__(self, referrals, sender, *, attempts=5, lease=60):
        if attempts<1 or lease<=0: raise ValueError('Invalid configuration')
        self.r,self.sender,self.attempts,self.lease=referrals,sender,attempts,lease
        with self.r.store.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS result_delivery(id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL, available REAL NOT NULL, owner TEXT, lease REAL NOT NULL)')
    def enqueue(self,key):
        token(key)
        result=self.r.result(key)
        payload=json.dumps(result,sort_keys=True,allow_nan=False)
        with self.r.store.connection() as db:
            db.execute('INSERT OR IGNORE INTO result_delivery VALUES(?,?,?,?,?,?,?)',(key,payload,'queued',0,time.time(),None,0))
        return key
    def discover(self):
        with self.r.store.connection() as db:
            keys=[r[0] for r in db.execute("SELECT id FROM referrals WHERE state='completed' AND id NOT IN (SELECT id FROM result_delivery)")]
        for key in keys: self.enqueue(key)
        return len(keys)
    def status(self,key):
        with self.r.store.connection() as db:
            row=db.execute('SELECT state,attempts FROM result_delivery WHERE id=?',(key,)).fetchone()
        if row is None: raise KeyError(key)
        return dict(id=key,state=row[0],attempts=row[1])
    def run_once(self):
        t=time.time(); owner=uuid.uuid4().hex
        with self.r.store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("UPDATE result_delivery SET state='dead' WHERE state='sending' AND lease<=? AND attempts>=?",(t,self.attempts))
            row=db.execute("SELECT id,payload,attempts FROM result_delivery WHERE attempts<? AND ((state='queued' AND available<=?) OR (state='sending' AND lease<=?)) ORDER BY available,id LIMIT 1",(self.attempts,t,t)).fetchone()
            if row is None:return None
            key,payload,n=row
            db.execute("UPDATE result_delivery SET state='sending',attempts=?,owner=?,lease=? WHERE id=?",(n+1,owner,t+self.lease,key))
        try:
            self.sender(key,json.loads(payload)); state='delivered'
        except Exception:
            state='dead' if n+1>=self.attempts else 'queued'
        with self.r.store.connection() as db:
            cur=db.execute("UPDATE result_delivery SET state=?,available=?,owner=NULL,lease=0 WHERE id=? AND owner=? AND state='sending' AND lease>?",(state,time.time()+min(300,2**min(n+1,9)),key,owner,time.time()))
            if cur.rowcount!=1:return None
        return self.status(key)
