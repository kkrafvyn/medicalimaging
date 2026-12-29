import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import inspect from '../api/inspect.js';
import status from '../api/status.js';
function response() { return { headers:{}, setHeader(k,v){this.headers[k]=v;}, status(n){this.code=n;return this;}, json(v){this.body=v;return this;} }; }
function request(body=Buffer.from('image'), headers={}) { const req=Readable.from([body]);req.method='POST';req.headers={'content-type':'image/png',host:'example.vercel.app',...headers};return req; }
test('inspection fails closed when the backend secret is absent',async()=>{
  const before=process.env.MEDICAL_API_TOKEN;delete process.env.MEDICAL_API_TOKEN;
  try{const res=response();await inspect(request(),res);assert.equal(res.code,503);assert.equal(res.headers['Cache-Control'],'no-store');}
  finally{if(before!==undefined)process.env.MEDICAL_API_TOKEN=before;}
});
test('cross-origin image requests are rejected before accessing the token',async()=>{
  const res=response();await inspect(request(undefined,{origin:'https://other.example'}),res);assert.equal(res.code,403);
});
test('unsupported files do not reach the backend',async()=>{
  process.env.MEDICAL_API_TOKEN='x'.repeat(40);
  try{const res=response();await inspect(request(undefined,{'content-type':'application/dicom'}),res);assert.equal(res.code,415);}finally{delete process.env.MEDICAL_API_TOKEN;}
});
test('oversized bodies are rejected before an upstream request',async()=>{
  process.env.MEDICAL_API_TOKEN='x'.repeat(40);
  try{const res=response();await inspect(request(undefined,{'content-length':String(5*1024*1024)}),res);assert.equal(res.code,413);}finally{delete process.env.MEDICAL_API_TOKEN;}
});
test('proxy authenticates server-side without returning the secret',async()=>{
  process.env.MEDICAL_API_TOKEN='test-secret-'.repeat(4);const originalFetch=globalThis.fetch;
  try{
    globalThis.fetch=async(url,options)=>{if(String(url).endsWith('/health'))return new Response('{"status":"ok"}',{status:200});assert.equal(options.headers.Authorization,`Bearer ${process.env.MEDICAL_API_TOKEN}`);assert.equal(options.redirect,'error');return new Response(JSON.stringify({format:'PNG',width:16,height:16}),{status:200});};
    const res=response();await inspect(request(),res);assert.equal(res.code,200);assert.equal(res.body.width,16);assert.equal(res.body.findings_available,false);assert.ok(!JSON.stringify(res.body).includes(process.env.MEDICAL_API_TOKEN));
  }finally{globalThis.fetch=originalFetch;delete process.env.MEDICAL_API_TOKEN;}
});
test('backend authentication errors do not leak upstream details',async()=>{
  process.env.MEDICAL_API_TOKEN='x'.repeat(40);const originalFetch=globalThis.fetch;
  try{globalThis.fetch=async(url)=>String(url).endsWith('/health')?new Response('{"status":"ok"}',{status:200}):new Response('secret details',{status:401});const res=response();await inspect(request(),res);assert.equal(res.code,502);assert.ok(!JSON.stringify(res.body).includes('secret details'));}
  finally{globalThis.fetch=originalFetch;delete process.env.MEDICAL_API_TOKEN;}
});
test('status tolerates a backend that does not yet publish model receipts',async()=>{
  const originalFetch=globalThis.fetch;
  try{globalThis.fetch=async(url)=>String(url).endsWith('/v1/models')?new Response('',{status:404}):new Response(JSON.stringify({status:'ok'}),{status:200});const res=response();await status({method:'GET'},res);assert.equal(res.code,200);assert.deepEqual(res.body.models.models,[]);}
  finally{globalThis.fetch=originalFetch;}
});
test('status recovers from a temporary gateway error during cold start',async()=>{
  const originalFetch=globalThis.fetch;let healthRequests=0;
  try{
    globalThis.fetch=async(url)=>{
      if(String(url).endsWith('/health')&&++healthRequests===1)return new Response('',{status:502});
      return new Response(JSON.stringify({status:'ok',models:[]}),{status:200});
    };
    const res=response();await status({method:'GET'},res);assert.equal(res.code,200);assert.equal(healthRequests,2);
  }finally{globalThis.fetch=originalFetch;}
});
