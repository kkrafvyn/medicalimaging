// Local development/test server that runs the same server-side API handlers.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import status from './api/status.js';
import analyze from './api/analyze.js';
import inspect from './api/inspect.js';
import jobs from './api/jobs.js';
const root=resolve(dirname(fileURLToPath(import.meta.url)),'public');
const handlers={'/api/status':status,'/api/analyze':analyze,'/api/inspect':inspect,'/api/jobs':jobs};
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.svg':'image/svg+xml'};
const server=createServer(async(req,res)=>{
  res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'");
  try{
    const path=new URL(req.url,'http://local.invalid').pathname;
    if(handlers[path]){
      res.status=code=>{res.statusCode=code;return res;};res.json=data=>res.end(JSON.stringify(data));
      await handlers[path](req,res);return;
    }
    if(req.method!=='GET'&&req.method!=='HEAD'){res.writeHead(405).end();return;}
    const file=resolve(root,'.'+decodeURIComponent(path==='/'?'/index.html':path));
    if(!file.startsWith(root+sep)){res.writeHead(403).end();return;}
    const data=await readFile(file);res.setHeader('Content-Type',types[extname(file)]||'application/octet-stream');res.end(req.method==='HEAD'?undefined:data);
  }catch{if(!res.headersSent)res.writeHead(404);res.end('Not found');}
});
server.listen(Number(process.env.PORT||4173),'127.0.0.1',()=>console.log('Research workspace: http://127.0.0.1:'+(process.env.PORT||4173)));
