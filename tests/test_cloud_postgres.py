"""Real PostgreSQL integration, isolated in an owned temporary schema.

Set TEST_DATABASE_URL. No SQLite or mock substitute is counted as a DB pass.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
from contextlib import contextmanager
from queue import LifoQueue, Empty
import pytest
from imaging_core.cloud_jobs import CloudJobs
from imaging_core.cloud_worker import CloudWorker


@pytest.fixture
def queue():
    dsn = os.environ.get('TEST_DATABASE_URL')
    if not dsn: pytest.skip('TEST_DATABASE_URL not configured: real PostgreSQL required')
    import psycopg
    from psycopg import sql
    schema = 'imaging_test_'+uuid4().hex
    with psycopg.connect(dsn,connect_timeout=15) as c:
        c.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    idle = LifoQueue()
    @contextmanager
    def connect():
        # Reuse client sessions while retaining independent concurrent DB
        # transactions. This avoids timing assertions depending on TLS setup.
        try: c = idle.get_nowait()
        except Empty: c = psycopg.connect(dsn, connect_timeout=15)
        try:
            c.execute(sql.SQL('SET LOCAL search_path TO {}').format(sql.Identifier(schema)))
            c.execute("SET LOCAL statement_timeout='15s'")
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            if not c.closed: idle.put(c)
    q = CloudJobs(connect)
    try:
        q.initialize()
        yield q
    finally:
        while not idle.empty(): idle.get_nowait().close()
        with psycopg.connect(dsn,connect_timeout=15) as c:
            c.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


def expire(queue, job):
    with queue.connect() as c:
        c.execute("UPDATE imaging_cloud_jobs SET lease_until=now()-interval '1 second' WHERE id=%s", (job,))


def test_concurrent_idempotent_submit_and_exclusive_claim(queue):
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda _:queue.submit('model@v1','a'*64,'cuda'),range(16)))
        rows = list(pool.map(lambda _:queue.claim('cuda'),range(16)))
    assert len(set(ids))==1
    assert sum(r is not None for r in rows)==1
    assert queue.claim('cpu') is None
    assert queue.depth('cuda')==1


def test_expired_lease_fencing_and_reclaim(queue):
    job = queue.submit('model@v1','a'*64,'cpu')
    first = queue.claim('cpu',300)
    assert queue.renew(job,first[3],300)
    expire(queue,job)
    assert not queue.renew(job,first[3])
    assert not queue.finish(job,first[3],'stale')
    second = queue.claim('cpu')
    assert first[3]!=second[3]
    assert not queue.fail(job,first[3])
    assert queue.finish(job,second[3],'immutable-result')
    assert queue.status(job)==('done',2,'immutable-result')
    assert queue.depth('cpu')==0


def test_bounded_retries_and_backoff(queue):
    job = queue.submit('model@v1','b'*64,'cpu')
    for attempt in range(3):
        row = queue.claim('cpu')
        assert row is not None
        assert queue.fail(job,row[3])
        assert queue.claim('cpu') is None
        with queue.connect() as c:
            c.execute("UPDATE imaging_cloud_jobs SET available_at=now() WHERE id=%s",(job,))
    assert queue.status(job)==('failed',3,None)
    assert queue.claim('cpu') is None


def test_expired_final_attempt_is_terminal(queue):
    job = queue.submit('model@v1','c'*64,'cpu')
    with queue.connect() as c:
        c.execute('UPDATE imaging_cloud_jobs SET max_attempts=1 WHERE id=%s',(job,))
    queue.claim('cpu')
    expire(queue,job)
    assert queue.claim('cpu') is None
    assert queue.status(job)[0]=='failed'


def test_worker_publishes_and_failure_requeues(queue):
    job = queue.submit('model@v1','d'*64,'cpu')
    assert CloudWorker(queue,'cpu',lambda *args:'result').run_once()
    assert queue.status(job)==('done',1,'result')
    job = queue.submit('model@v1','e'*64,'cpu')
    def fail(*args): raise ValueError('Synthetic model failure')
    with pytest.raises(ValueError): CloudWorker(queue,'cpu',fail).run_once()
    assert queue.status(job)==('queued',1,None)


def test_dashboard_pagination_and_existing_schema_upgrade(queue):
    jobs=[queue.submit('model@v1',digit*64,'cpu') for digit in ('1','2','3')]
    page=queue.list_jobs(2)
    assert [row['id'] for row in page]==[str(j) for j in reversed(jobs[1:])]
    older=queue.list_jobs(2,page[-1]['id'])
    assert [row['id'] for row in older]==[str(jobs[0])]
    assert all(r['state']=='queued' and r['created_at'] for r in page+older)
    # Exercise additive migration for the original queue table, not only a fresh schema.
    with queue.connect() as c:
        c.execute('ALTER TABLE imaging_cloud_jobs DROP COLUMN created_at CASCADE')
    queue.initialize()
    assert len(queue.list_jobs())==3
