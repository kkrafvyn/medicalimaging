"""PostgreSQL distributed research jobs. No patient data in queue payloads."""
import uuid
import re

SCHEMA = '''CREATE TABLE IF NOT EXISTS imaging_cloud_jobs (
 id uuid PRIMARY KEY, model text NOT NULL, input_key text NOT NULL,
 device text NOT NULL CHECK(device IN ('cpu','cuda')),
 state text NOT NULL DEFAULT 'queued', attempts integer NOT NULL DEFAULT 0,
 max_attempts integer NOT NULL DEFAULT 3, available_at timestamptz NOT NULL DEFAULT now(),
 lease_until timestamptz, token uuid, result_key text,
 UNIQUE(model,input_key,device));'''

class CloudJobs:
    def __init__(self, connect): self.connect = connect
    def initialize(self):
        with self.connect() as c:
            c.execute(SCHEMA)
            c.execute('CREATE INDEX IF NOT EXISTS imaging_cloud_claim ON imaging_cloud_jobs(device,state,available_at)')
    def submit(self, model, input_key, device):
        if (device not in ('cpu','cuda') or not isinstance(model,str) or not 0<len(model)<=256
                or not isinstance(input_key,str) or not re.fullmatch('[a-f0-9]{64}',input_key)):
            raise ValueError('Invalid job')
        with self.connect() as c:
            return c.execute('''INSERT INTO imaging_cloud_jobs(id,model,input_key,device) VALUES (%s,%s,%s,%s)
            ON CONFLICT(model,input_key,device) DO UPDATE SET model=excluded.model RETURNING id''', (uuid.uuid4(),model,input_key,device)).fetchone()[0]
    def claim(self, device, seconds=300):
        if device not in ('cpu','cuda') or not 1<=seconds<=3600: raise ValueError('Invalid lease')
        with self.connect() as c:
            c.execute("UPDATE imaging_cloud_jobs SET state='failed',token=NULL WHERE state='running' AND lease_until<=now() AND attempts>=max_attempts")
            return c.execute('''WITH candidate AS (SELECT id FROM imaging_cloud_jobs WHERE device=%s AND attempts<max_attempts AND
            ((state='queued' AND available_at<=now()) OR (state='running' AND lease_until<=now())) ORDER BY available_at,id FOR UPDATE SKIP LOCKED LIMIT 1)
            UPDATE imaging_cloud_jobs j SET state='running', attempts=attempts+1,token=%s,lease_until=now()+%s*interval '1 second'
            FROM candidate WHERE j.id=candidate.id RETURNING j.id,j.model,j.input_key,j.token''',(device,uuid.uuid4(),seconds)).fetchone()
    def finish(self, job, token, result_key):
        if not isinstance(result_key, str) or not result_key or len(result_key)>1024:
            raise ValueError('Invalid result key')
        with self.connect() as c:
            return c.execute("UPDATE imaging_cloud_jobs SET state='done',result_key=%s,token=NULL WHERE id=%s AND token=%s AND state='running' AND lease_until>now()",(result_key,job,token)).rowcount==1
    def fail(self, job, token):
        with self.connect() as c:
            return c.execute("UPDATE imaging_cloud_jobs SET state=CASE WHEN attempts>=max_attempts THEN 'failed' ELSE 'queued' END, available_at=now()+interval '30 seconds'*attempts,token=NULL WHERE id=%s AND token=%s AND state='running' AND lease_until>now()",(job,token)).rowcount==1
    def status(self, job):
        with self.connect() as c:
            return c.execute('SELECT state,attempts,result_key FROM imaging_cloud_jobs WHERE id=%s',(job,)).fetchone()

    def renew(self, job, token, seconds=300):
        if not 1 <= seconds <= 3600: raise ValueError('Invalid lease')
        with self.connect() as c:
            return c.execute("UPDATE imaging_cloud_jobs SET lease_until=now()+%s*interval '1 second' WHERE id=%s AND token=%s AND state='running' AND lease_until>now()", (seconds,job,token)).rowcount==1

    def depth(self, device):
        if device not in ('cpu','cuda'): raise ValueError('Invalid device')
        with self.connect() as c:
            return c.execute("SELECT count(*) FROM imaging_cloud_jobs WHERE device=%s AND ((state='queued' AND attempts<max_attempts AND available_at<=now()) OR state='running')", (device,)).fetchone()[0]

def run_one(queue, device, execute):
    row=queue.claim(device)
    if row is None: return False
    job,model,key,token=row
    try: result=execute(model,key,str(token))
    except Exception:
        queue.fail(job,token); raise
    if not queue.finish(job,token,result): raise RuntimeError('Lease lost; result not published')
    return True
