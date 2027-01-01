"""Signed research result delivery to an operator-configured HTTPS endpoint."""
import hashlib,hmac,json,time
from urllib.parse import urlsplit
import httpx
from .referrals import token

class SignedWebhook:
    def __init__(self,url,secret,*,transport=None):
        u=urlsplit(url)
        if u.scheme!='https' or not u.hostname or u.username or u.password or u.fragment or u.query: raise ValueError('Trusted HTTPS URL required')
        if not isinstance(secret,bytes) or len(secret)<32: raise ValueError('At least 32 secret bytes required')
        self.url,self.secret=url,secret
        self.client=httpx.Client(timeout=20,follow_redirects=False,transport=transport,trust_env=False)
    def __call__(self,key,result):
        token(key)
        if result['referral'].get('id')!=key or result['referral'].get('clinical_enabled') is not False or result['report'].get('status')!='preliminary': raise ValueError('Invalid research result')
        body=json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        stamp=str(int(time.time()))
        signature=hmac.new(self.secret,stamp.encode()+b'.'+key.encode()+b'.'+body,hashlib.sha256).hexdigest()
        response=self.client.post(self.url,content=body,headers={'Content-Type':'application/json','Idempotency-Key':key,'X-Imaging-Timestamp':stamp,'X-Imaging-Signature':signature})
        response.raise_for_status()
    def close(self): self.client.close()
