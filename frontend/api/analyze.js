import { backendUrl, json, readBody, MAX_BYTES, waitForBackend } from './_backend.js';

export const config = { api: { bodyParser: false } };

export default async function handler(req, res) {
  if (req.method !== 'POST') { res.setHeader('Allow', 'POST'); return json(res, 405, { error: 'Method not allowed' }); }
  if (req.headers['x-research-mode'] !== 'experimental') return json(res, 400, { error: 'Enable experimental research analysis first.' });
  if (req.headers.origin) {
    try { if (new URL(req.headers.origin).host !== req.headers.host) return json(res, 403, { error: 'Origin not allowed' }); }
    catch { return json(res, 403, { error: 'Origin not allowed' }); }
  }
  const token=process.env.MEDICAL_API_TOKEN||'';
  if (token.length<32) return json(res,503,{error:'The secure backend connection is not configured.'});
  const type=(req.headers['content-type']||'').split(';')[0];
  if (!['image/png','image/jpeg'].includes(type)) return json(res,415,{error:'Choose a PNG or JPEG image.'});
  try {
    const data=await readBody(req), deadline=Date.now()+55000, base=backendUrl();
    await waitForBackend(base,deadline-5000);
    const response=await fetch(`${base}/v1/images/analyze`,{
      method:'POST',redirect:'error',signal:AbortSignal.timeout(Math.max(1,deadline-Date.now())),
      headers:{'Content-Type':type,Authorization:`Bearer ${token}`,'X-Research-Mode':'experimental'},body:data
    });
    if(!response.ok) return json(res,[400,413,415,422,503].includes(response.status)?response.status:502,
      {error:response.status===503?'Experimental models are not available yet.':'The backend could not analyze this image. Try another supported research image.'});
    const result=await response.json();
    if(result.clinical_use!==false||result.experimental!==true) return json(res,502,{error:'Unexpected model response.'});
    return json(res,200,result);
  } catch(error) {
    if(error.message==='too_large')return json(res,413,{error:`Images must be no larger than ${MAX_BYTES/1024/1024} MB.`});
    if(error.message==='empty')return json(res,422,{error:'The image is empty.'});
    return json(res,503,{error:'The research backend may be waking up. Please retry in a moment.'});
  }
}
