// Single-operator research queue proxy. The cloud bearer token never enters JS sent to the browser.
import { json } from './_backend.js';
import { timingSafeEqual } from 'node:crypto';
export const config = { api: { bodyParser: false } };
const UUID=/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const STATES=new Set(['queued','running','done','failed']);
export default async function handler(req,res){
  if(!['GET','POST'].includes(req.method)){res.setHeader('Allow','GET, POST');return json(res,405,{error:'Method not allowed'});}
  // This proxy exposes one trusted operator's queue. Restrict deployment access.
  if(req.headers.origin){try{if(new URL(req.headers.origin).host!==req.headers.host)return json(res,403,{error:'Origin not allowed'});}catch{return json(res,403,{error:'Origin not allowed'});}}
  const token=process.env.CLOUD_API_TOKEN||'',raw=process.env.CLOUD_API_URL,key=process.env.CLOUD_DASHBOARD_KEY||'';
  if(token.length<32||!raw||key.length<32||key.length>256||key===token)return json(res,503,{configured:false,error:'Cloud jobs are not connected. The operator must configure secure dashboard access and the private cloud service.'});
  if(req.method==='POST'&&req.headers['x-research-mode']!=='experimental')return json(res,400,{error:'Research acknowledgement required.'});
  let base;
  try{const u=new URL(raw);if(u.protocol!=='https:'||u.username||u.password||u.pathname!=='/'||u.search||u.hash)throw Error();base=u.origin;}
  catch{return json(res,503,{configured:false,error:'Cloud jobs connection is not configured correctly.'});}
  const params=new URL(req.url||'/api/jobs','https://local.invalid').searchParams;
  if(params.size===1&&params.get('connection')==='1'&&params.getAll('connection').length===1&&req.method==='GET')return json(res,200,{configured:true,requires_access:true});
  const supplied=Buffer.from(req.headers['x-dashboard-access']||'');
  const expected=Buffer.from(key);
  if(supplied.length!==expected.length||!timingSafeEqual(supplied,expected))return json(res,401,{error:'Enter the operator access key to view research jobs.'});
  const allowed=new Set(['models','id','before']);
  if([...params.keys()].some(k=>!allowed.has(k)||params.getAll(k).length!==1))return json(res,400,{error:'Invalid job query.'});
  const id=params.get('id'),before=params.get('before'),models=params.get('models');
  if((id!==null&&!UUID.test(id))||(before!==null&&!UUID.test(before))||(models!==null&&models!=='1')||[id,before,models].filter(v=>v!==null).length>1)
    return json(res,400,{error:'Invalid job query.'});
  try{
    let body,path='/v1/jobs'+(before?`?before=${encodeURIComponent(before)}`:'');
    if(models)path='/v1/job-models';else if(id)path=`/v1/jobs/${id}`;
    if(req.method==='POST'){
      if(params.size)return json(res,400,{error:'Submission does not accept query parameters.'});
      if((req.headers['content-type']||'').split(';')[0]!=='application/json')return json(res,415,{error:'JSON required.'});
      let size=0,chunks=[];
      for await(const chunk of req){const bytes=Buffer.isBuffer(chunk)?chunk:Buffer.from(chunk);size+=bytes.length;if(size>2048)return json(res,413,{error:'Job request is too large.'});chunks.push(bytes);}
      let value;try{value=JSON.parse(Buffer.concat(chunks).toString('utf8'));}catch{return json(res,400,{error:'Invalid JSON.'});}
      if(!value||typeof value!=='object'||Array.isArray(value)||Object.keys(value).some(k=>!['model','device','input_key'].includes(k))||typeof value.model!=='string'||!value.model.length||value.model.length>256||!['cpu','cuda'].includes(value.device)||typeof value.input_key!=='string'||!/^[a-f0-9]{64}$/.test(value.input_key))return json(res,422,{error:'Choose a qualified model, device and valid input digest.'});
      body=JSON.stringify(value);
    }
    const response=await fetch(base+path,{method:req.method,redirect:'error',cache:'no-store',signal:AbortSignal.timeout(15000),headers:{Authorization:`Bearer ${token}`,'X-Research-Mode':'experimental',...(body?{'Content-Type':'application/json'}:{})},...(body?{body}:{})});
    if(!response.ok)return json(res,[404,422].includes(response.status)?response.status:503,{error:response.status===404?'Job not found.':'The cloud queue is unavailable or rejected the request. No submission was automatically retried.'});
    const data=await response.json();
    if(data.research_only!==true||data.clinical_use!==false)throw Error('Unexpected queue response');
    // Select known fields; never relay worker exceptions, credentials or URLs.
    if(models){
      if(!Array.isArray(data.models)||data.models.some(m=>typeof m.id!=='string'||!Array.isArray(m.devices)||m.devices.some(d=>!['cpu','cuda'].includes(d))))throw Error();
      return json(res,200,{models:data.models.map(m=>({id:m.id,devices:m.devices})),research_only:true,clinical_use:false});
    }
    if(req.method==='POST'){if(!UUID.test(data.id))throw Error();return json(res,202,{id:data.id,research_only:true,clinical_use:false});}
    const clean=row=>{
      if(!STATES.has(row.state)||!Number.isInteger(row.attempts)||row.attempts<0)throw Error();
      if(row.result_key!==null&&row.result_key!==undefined&&(typeof row.result_key!=='string'||row.result_key.length>1024))throw Error();
      return {state:row.state,attempts:row.attempts,result_key:row.result_key??null};
    };
    if(id)return json(res,200,{id,...clean(data),research_only:true,clinical_use:false});
    if(!Array.isArray(data.jobs)||data.jobs.length>100||(data.next_cursor!==null&&!UUID.test(data.next_cursor)))throw Error();
    const jobs=data.jobs.map(row=>{
      if(!UUID.test(row.id)||typeof row.model!=='string'||!['cpu','cuda'].includes(row.device)||!/^[a-f0-9]{64}$/.test(row.input_key)||!Number.isInteger(row.max_attempts)||row.max_attempts<1||!Number.isFinite(Date.parse(row.created_at)))throw Error();
      return {id:row.id,model:row.model,device:row.device,input_key:row.input_key,max_attempts:row.max_attempts,created_at:row.created_at,...clean(row)};
    });
    return json(res,200,{jobs,next_cursor:data.next_cursor,research_only:true,clinical_use:false});
  }catch{return json(res,503,{error:'Unable to reach the cloud queue. A submitted job may still be accepted; refresh before trying again.'});}
}
