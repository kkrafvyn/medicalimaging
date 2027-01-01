import {test} from 'node:test';
import assert from 'node:assert/strict';
import {Readable} from 'node:stream';
import jobs from '../api/jobs.js';
const id='b5a090e8-1391-4604-9956-28b846189455';
const response=()=>({headers:{},setHeader(k,v){this.headers[k]=v;},status(code){this.code=code;return this;},json(body){this.body=body;return this;}});
function request({method='GET',url='/api/jobs',body='',headers={}}={}){const req=Readable.from([Buffer.from(body)]);Object.assign(req,{method,url,headers:{host:'research.example','x-dashboard-access':'operator-access-'.repeat(3),...headers}});return req;}
async function configured(run){
  const keys=['CLOUD_API_TOKEN','CLOUD_API_URL','CLOUD_DASHBOARD_KEY'];const old=Object.fromEntries(keys.map(k=>[k,process.env[k]])),fetch=globalThis.fetch;
  process.env.CLOUD_API_TOKEN='upstream-secret-'.repeat(3);process.env.CLOUD_API_URL='https://cloud.example';process.env.CLOUD_DASHBOARD_KEY='operator-access-'.repeat(3);
  try{await run();}finally{globalThis.fetch=fetch;for(const k of keys){if(old[k]===undefined)delete process.env[k];else process.env[k]=old[k];}}
}
test('jobs fail closed when unconfigured and never call upstream',()=>configured(async()=>{
  delete process.env.CLOUD_API_TOKEN;globalThis.fetch=()=>assert.fail('Must not fetch');const res=response();await jobs(request(),res);assert.equal(res.code,503);assert.equal(res.body.configured,false);
}));
test('cloud queue requires separate operator access and rejects cross-origin reads',()=>configured(async()=>{
  globalThis.fetch=()=>assert.fail('Must not fetch');
  for(const [headers,code] of [[{'x-dashboard-access':''},401],[{origin:'https://other.example'},403]]){const res=response();await jobs(request({headers}),res);assert.equal(res.code,code);}
  const res=response();await jobs(request({url:'/api/jobs?connection=1',headers:{'x-dashboard-access':''}}),res);assert.equal(res.code,200);assert.equal(res.body.requires_access,true);
}));
test('invalid queries and non-HTTPS upstream are rejected',()=>configured(async()=>{
  globalThis.fetch=()=>assert.fail('Must not fetch');
  for(const query of ['?id=../../health','?before=bad','?id=','?models=1&id='+id,'?unknown=x','?models=1&models=1']){const res=response();await jobs(request({url:'/api/jobs'+query}),res);assert.equal(res.code,400,query);}
  process.env.CLOUD_API_URL='http://cloud.example';const res=response();await jobs(request(),res);assert.equal(res.code,503);
}));
test('list proxy authenticates upstream, bounds fields and excludes credentials',()=>configured(async()=>{
  globalThis.fetch=async(url,opts)=>{
    assert.equal(url,'https://cloud.example/v1/jobs');assert.equal(opts.redirect,'error');assert.equal(opts.headers.Authorization,'Bearer '+process.env.CLOUD_API_TOKEN);assert.equal(opts.headers['X-Research-Mode'],'experimental');
    return Response.json({research_only:true,clinical_use:false,jobs:[{id,model:'test@v1',device:'cpu',input_key:'a'.repeat(64),state:'running',attempts:1,max_attempts:3,result_key:null,created_at:'2027-01-01T00:00:00Z',secret:'private'}],next_cursor:null});
  };
  const res=response();await jobs(request(),res);assert.equal(res.code,200);assert.equal(res.headers['Cache-Control'],'no-store');assert.equal(res.body.jobs[0].state,'running');assert.ok(!JSON.stringify(res.body).includes('private'));assert.ok(!JSON.stringify(res.body).includes(process.env.CLOUD_API_TOKEN));
}));
test('model allowlist and single-job status are forwarded safely',()=>configured(async()=>{
  globalThis.fetch=async url=>Response.json(url.endsWith('/v1/job-models')?{research_only:true,clinical_use:false,models:[{id:'qualified',devices:['cpu'],path:'secret/path'}]}:{research_only:true,clinical_use:false,state:'done',attempts:2,result_key:'results/immutable'});
  const a=response();await jobs(request({url:'/api/jobs?models=1'}),a);assert.deepEqual(a.body.models,[{id:'qualified',devices:['cpu']}]);
  const b=response();await jobs(request({url:'/api/jobs?id='+id}),b);assert.equal(b.body.state,'done');
}));
test('submission requires acknowledgement, valid data and has no automatic retry',()=>configured(async()=>{
  let calls=0;globalThis.fetch=async(url,opts)=>{calls++;assert.equal(opts.method,'POST');assert.equal(JSON.parse(opts.body).input_key,'a'.repeat(64));return Response.json({id,research_only:true,clinical_use:false});};
  const body=JSON.stringify({model:'qualified',device:'cpu',input_key:'a'.repeat(64)}),headers={'content-type':'application/json','x-research-mode':'experimental'};
  let res=response();await jobs(request({method:'POST',body,headers:{'content-type':'application/json'}}),res);assert.equal(res.code,400);
  res=response();await jobs(request({method:'POST',body,headers}),res);assert.equal(res.code,202);assert.equal(calls,1);
  res=response();await jobs(request({method:'POST',body:'x'.repeat(2049),headers}),res);assert.equal(res.code,413);
  res=response();await jobs(request({method:'POST',body:'null',headers}),res);assert.equal(res.code,422);
  globalThis.fetch=async()=>{calls++;throw Error('private upstream detail');};res=response();await jobs(request({method:'POST',body,headers}),res);assert.equal(res.code,503);assert.equal(calls,2);assert.ok(!JSON.stringify(res.body).includes('private upstream detail'));
}));
test('unexpected clinical responses and invalid queue states fail closed',()=>configured(async()=>{
  globalThis.fetch=async()=>Response.json({research_only:true,clinical_use:true,jobs:[],next_cursor:null});let res=response();await jobs(request(),res);assert.equal(res.code,503);
  globalThis.fetch=async()=>Response.json({research_only:true,clinical_use:false,state:'invented',attempts:1,result_key:null});res=response();await jobs(request({url:'/api/jobs?id='+id}),res);assert.equal(res.code,503);
}));
