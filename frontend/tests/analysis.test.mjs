import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import analyze from '../api/analyze.js';
const response=()=>({headers:{},setHeader(k,v){this.headers[k]=v;},status(code){this.code=code;return this;},json(body){this.body=body;return this;}});
function request(headers={}){const req=Readable.from([Buffer.from('synthetic')]);req.method='POST';req.headers={'content-type':'image/png',host:'test.vercel.app','x-research-mode':'experimental',...headers};return req;}
test('experimental analysis requires explicit opt-in',async()=>{
  const res=response();await analyze(request({'x-research-mode':''}),res);assert.equal(res.code,400);
});
test('research proxy fails closed without its secret',async()=>{
  const before=process.env.MEDICAL_API_TOKEN;delete process.env.MEDICAL_API_TOKEN;
  try{const res=response();await analyze(request(),res);assert.equal(res.code,503);}finally{if(before!==undefined)process.env.MEDICAL_API_TOKEN=before;}
});
test('cross-origin research submissions are rejected',async()=>{
  const res=response();await analyze(request({origin:'https://wrong.example'}),res);assert.equal(res.code,403);
});
test('experimental proxy authenticates but never invents a clinical response',async()=>{
  const before=process.env.MEDICAL_API_TOKEN, originalFetch=globalThis.fetch;process.env.MEDICAL_API_TOKEN='x'.repeat(40);
  try{
    globalThis.fetch=async(url,options)=>{
      if(url.endsWith('/health'))return new Response('{"status":"ok"}');
      assert.equal(options.headers['X-Research-Mode'],'experimental');assert.equal(options.headers.Authorization,'Bearer '+'x'.repeat(40));
      return new Response(JSON.stringify({clinical_use:false,experimental:true,anatomy:{status:'abstained'},localization:{status:'not_supported'}}));
    };
    const res=response();await analyze(request(),res);assert.equal(res.code,200);assert.equal(res.body.anatomy.status,'abstained');assert.ok(!JSON.stringify(res.body).includes('x'.repeat(40)));
    globalThis.fetch=async(url)=>new Response(url.endsWith('/health')?'{"status":"ok"}':'{"clinical_use":true,"experimental":true}');
    const bad=response();await analyze(request(),bad);assert.equal(bad.code,502);
  }finally{globalThis.fetch=originalFetch;if(before===undefined)delete process.env.MEDICAL_API_TOKEN;else process.env.MEDICAL_API_TOKEN=before;}
});
