"""Research interoperability clients; explicit trusted endpoint configuration."""
import re, json
from urllib.parse import urlsplit, quote
import httpx

class Remote:
    def __init__(self, base, token=None, *, transport=None):
        u=urlsplit(base)
        if u.scheme!='https' or not u.hostname or u.username or u.password or u.query or u.fragment: raise ValueError('HTTPS base required')
        self.client=httpx.Client(base_url=base.rstrip('/')+'/',headers={'Authorization':'Bearer '+token} if token else {},timeout=30,follow_redirects=False,transport=transport)
    def request(self,method,path,**kwargs):
        r=self.client.request(method,path,**kwargs); r.raise_for_status(); return r
    def close(self): self.client.close()

def uid(v):
    if not isinstance(v,str) or len(v)>64 or not re.fullmatch(r'(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*))+',v): raise ValueError('Invalid DICOM UID')
    return v

class Dicomweb(Remote):
    def search(self,**filters): return self.request('GET','studies',params=filters,headers={'Accept':'application/dicom+json'}).json()
    def retrieve(self,study,series,instance):
        return self.request('GET',f'studies/{uid(study)}/series/{uid(series)}/instances/{uid(instance)}',headers={'Accept':'multipart/related; type="application/dicom"'}).content
    def store(self,instances):
        import uuid
        boundary=uuid.uuid4().hex
        if not instances or any(not isinstance(x,bytes) or not x for x in instances): raise ValueError('DICOM bytes required')
        body=b''.join(b'--'+boundary.encode()+b'\r\nContent-Type: application/dicom\r\n\r\n'+x+b'\r\n' for x in instances)+b'--'+boundary.encode()+b'--\r\n'
        return self.request('POST','studies',content=body,headers={'Content-Type':f'multipart/related; type="application/dicom"; boundary={boundary}','Accept':'application/dicom+json'}).json()

class HealthGrid(Remote):
    def publish(self,result):
        report=result['report']; job=result['referral']
        if report.get('status')!='preliminary' or job.get('clinical_enabled') is not False: raise ValueError('Research only')
        key=report['id']
        if not re.fullmatch(r'[A-Za-z0-9.-]{1,64}',key): raise ValueError('Invalid FHIR id')
        return self.request('PUT','DiagnosticReport/'+key,json=report,headers={'Content-Type':'application/fhir+json','Accept':'application/fhir+json'})

def hl7_referral(message):
    """Restricted HL7 v2 ORM O01 parser; no demographic extraction."""
    if not isinstance(message,str) or len(message)>100000: raise ValueError('Invalid message')
    rows=[x.split('|') for x in message.replace('\r\n','\r').replace('\n','\r').strip('\r').split('\r')]
    if not rows or rows[0][0]!='MSH' or len(rows[0])<12 or rows[0][8].split('^')[:2]!=['ORM','O01']: raise ValueError('Expected ORM O01')
    orders=[x for x in rows if x[0]=='ORC']; obs=[x for x in rows if x[0]=='OBR']
    if len(orders)!=1 or len(obs)!=1 or len(orders[0])<3 or orders[0][1]!='NW' or len(obs[0])<5: raise ValueError('Single new order required')
    from .referrals import token
    return {'external_id':token(orders[0][2].split('^')[0]),'message_id':token(rows[0][9]),'procedure':obs[0][4]}
