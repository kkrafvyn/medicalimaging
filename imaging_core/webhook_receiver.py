"""Durable authenticated research result inbox; no clinical side effects."""
import hashlib,hmac,json,sqlite3,time
from .referrals import token

class WebhookInbox:
    def __init__(self,path,secret,*,clock=time.time,window=300,max_bytes=4*1024*1024):
        if not isinstance(secret,bytes) or len(secret)<32: raise ValueError('Secret too short')
        self.path,self.secret,self.clock,self.window,self.max_bytes=path,secret,clock,window,max_bytes
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS webhook_inbox (id TEXT PRIMARY KEY, digest TEXT NOT NULL, body BLOB NOT NULL, received REAL NOT NULL)')
    def receive(self,key,stamp,signature,body):
        token(key)
        if not isinstance(body,bytes) or len(body)>self.max_bytes: raise ValueError('Invalid body size')
        if not isinstance(stamp,str) or not stamp.isascii() or not stamp.isdecimal() or len(stamp)>12 or abs(self.clock()-int(stamp))>self.window: raise ValueError('Expired timestamp')
        expected=hmac.new(self.secret,stamp.encode()+b'.'+key.encode()+b'.'+body,hashlib.sha256).hexdigest()
        if not isinstance(signature,str) or not signature.isascii() or not hmac.compare_digest(expected,signature): raise ValueError('Invalid signature')
        result=json.loads(body)
        if result['referral'].get('id')!=key or result['referral'].get('clinical_enabled') is not False or result['report'].get('status')!='preliminary': raise ValueError('Invalid research result')
        digest=hashlib.sha256(body).hexdigest()
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT digest FROM webhook_inbox WHERE id=?',(key,)).fetchone()
            if old:
                if old[0]!=digest: raise ValueError('Conflicting delivery')
                return False
            db.execute('INSERT INTO webhook_inbox VALUES (?,?,?,?)',(key,digest,body,self.clock()))
        return True

def mount_inbox(app,path,secret):
    from fastapi import Request, HTTPException
    inbox=WebhookInbox(path,secret)
    @app.post('/v1/integration/webhook')
    async def receive(request:Request):
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>inbox.max_bytes: raise HTTPException(413,'Payload too large')
            body.extend(chunk)
        try:
            accepted=inbox.receive(request.headers.get('Idempotency-Key'),request.headers.get('X-Imaging-Timestamp'),request.headers.get('X-Imaging-Signature'),bytes(body))
        except (ValueError,KeyError,TypeError,AttributeError):
            raise HTTPException(400,'Invalid or conflicting signed result')
        return {'accepted':accepted,'duplicate':not accepted}
