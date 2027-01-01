import sqlite3
from contextlib import contextmanager
from imaging_core.delivery import DeliveryQueue
class Store:
    def __init__(self,path): self.path=path
    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path)
        try:
            with db: yield db
        finally: db.close()
class Referrals:
    def __init__(self,path): self.store=Store(path)
    def result(self,key): return {'referral':{'id':key,'clinical_enabled':False},'report':{'status':'preliminary'}}
def test_delivery_persistence(tmp_path):
    r=Referrals(tmp_path/'db'); sent=[]
    q=DeliveryQueue(r,lambda k,p:sent.append((k,p)))
    q.enqueue('abc'); q.enqueue('abc')
    q=DeliveryQueue(r,lambda k,p:sent.append((k,p)))
    assert q.run_once()['state']=='delivered'
    assert q.run_once() is None and len(sent)==1
    assert sent[0][1]['report']['status']=='preliminary'
def test_delivery_retry_dead(tmp_path):
    r=Referrals(tmp_path/'db')
    def fail(*args): raise OSError()
    q=DeliveryQueue(r,fail,attempts=2); q.enqueue('abc')
    assert q.run_once()['state']=='queued'
    assert q.run_once() is None
    with r.store.connection() as db: db.execute('UPDATE result_delivery SET available=0')
    assert q.run_once()['state']=='dead'
    assert q.run_once() is None
